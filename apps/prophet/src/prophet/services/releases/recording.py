"""Execution evidence and transactional publication of completed product releases."""
import asyncio
import gzip
import hashlib
import importlib.metadata
import importlib.util
import json
import logging
import platform
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

from common.schemas.forecast_release import ForecastArtifact
from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import JSONB

from prophet.config import load_config
from prophet.db.locks import Writer, transaction
from prophet.services.releases.artifact_objects import create_artifact_object

logger = logging.getLogger(__name__)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def provenance(config):
    packages = {d.metadata['Name']: d.version for d in importlib.metadata.distributions()}
    sources = {}
    for name in ('prophet', 'forecast', 'forecast_core', 'common'):
        spec = importlib.util.find_spec(name)
        if spec and spec.submodule_search_locations:
            root = Path(next(iter(spec.submodule_search_locations)))
            sources[name] = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in sorted(root.rglob('*.py'))}
    return {'python': platform.python_version(), 'packages': packages, 'source_sha256': sources,
            'models_registry': config.models_registry,
            'prophet_config': getattr(config, 'project_config', {}).get('prophet', {})}


def _prepare_artifact(
    name: str, content: bytes, model_info: dict, row_count: int, columns: list[str],
) -> tuple[bytes, str, datetime]:
    digest = hashlib.sha256(content).hexdigest()
    artifact = ForecastArtifact(
        name=name, sha256=digest, row_count=row_count, columns=columns,
        csv_text=content.decode('utf-8'), model_info=model_info,
    )
    return gzip.compress(content, mtime=0), digest, artifact.issue_time()


class RunRecorder:
    def __init__(self, run_id: UUID, writer: Writer, *, s3_product: str | None = None):
        self.run_id = run_id
        self.writer = writer
        self.s3_product = s3_product

    @classmethod
    async def begin(cls, product, trigger, config, *, writer, details=None) -> 'RunRecorder':
        from common.schemas.forecast_release import RELEASE_ARTIFACTS
        if product not in RELEASE_ARTIFACTS:
            raise ValueError('Expected one supported forecast product')
        run_id = uuid4()
        if trigger not in ('manual', 'scheduled'):
            raise ValueError('Unknown run trigger')
        scope = str(config.workdir.resolve())
        storage = load_config(getattr(config, 'project_config', {})).artifact_storage
        details = provenance(config) if details is None else details
        async with transaction(writer) as session:
            await session.execute(text("""INSERT INTO forecast_run
                (id,scope,product,trigger,started_at,status,provenance)
                VALUES (:run_id,:scope,:product,:trigger,:now,'running',:provenance)""").bindparams(bindparam('provenance', type_=JSONB)), {'run_id': run_id, 'scope': scope, 'product': product, 'trigger': trigger, 'now': datetime.now(UTC), 'provenance': details})
        return cls(run_id, writer, s3_product=product if storage == 's3' else None)

    async def snapshot(self, inputs):
        payload = inputs.model_dump(mode='json')
        from prophet.services.releases.status import input_diagnostics
        await self.snapshot_payload(payload, input_diagnostics(inputs))

    async def snapshot_payload(self, payload, diagnostics):
        async with transaction(self.writer) as session:
            result = await session.execute(text("""UPDATE forecast_run SET input_snapshot=:payload,input_sha256=:input_sha256,
                provenance=jsonb_set(provenance,'{input_diagnostics}',:input_diagnostics)
                WHERE id=:run_id AND status='running' AND input_snapshot IS NULL""").bindparams(bindparam('payload', type_=JSONB), bindparam('input_diagnostics', type_=JSONB)), {'payload': payload, 'input_sha256': fingerprint(payload), 'input_diagnostics': diagnostics, 'run_id': self.run_id})
            if result.rowcount != 1:
                raise RuntimeError('Run snapshot can only be recorded once')

    async def store(self, name: str, content: bytes, model_info: dict, row_count: int, columns: list[str]) -> None:
        if row_count < 1:
            raise ValueError('Cannot record an empty forecast')

        columns = list(columns)
        compressed, digest, issue_time = await asyncio.to_thread(
            _prepare_artifact, name, content, model_info, row_count, columns,
        )
        object_key = None
        if self.s3_product is not None:
            # Complete the upload before opening the artifact transaction.
            object_key = await asyncio.to_thread(create_artifact_object, self.s3_product, self.run_id, name, compressed)
        insert = """INSERT INTO forecast_artifact
            (run_id,name,status,created_at,csv_gzip,object_key,sha256,row_count,columns,model_info,issue_time)
            VALUES (:run_id,:name,'stored',:now,:csv_gzip,:object_key,:sha256,:row_count,:columns,:model_info,:issue_time)
        """
        if object_key is not None:
            insert += 'ON CONFLICT (run_id,name) DO NOTHING'
        json_parameters = (bindparam('columns', type_=JSONB), bindparam('model_info', type_=JSONB))
        values = {
            'run_id': self.run_id, 'name': name, 'now': datetime.now(UTC),
            'csv_gzip': compressed if object_key is None else None, 'object_key': object_key, 'sha256': digest,
            'row_count': row_count, 'columns': columns, 'model_info': model_info, 'issue_time': issue_time,
        }
        async with transaction(self.writer) as session:
            result = await session.execute(text(insert).bindparams(*json_parameters), values)
            if object_key is not None and result.rowcount == 0:
                matches = await session.scalar(text("""SELECT 1 FROM forecast_artifact
                    WHERE run_id=:run_id AND name=:name AND status='stored'
                    AND (object_key,sha256,row_count,columns,model_info,issue_time)
                        = (:object_key,:sha256,:row_count,:columns,:model_info,:issue_time)
                """).bindparams(*json_parameters), values)
                if matches is None:
                    raise ValueError(f'Conflicting forecast artifact row: {self.run_id}/{name}')

    async def finish(self, error=None):
        status = ('succeeded' if error is None else
                  'failed' if isinstance(error, Exception) else 'interrupted')
        message = f'{type(error).__name__}: {error}'[:2000] if error is not None else None
        async with transaction(self.writer) as session:
            result = await session.execute(text("""UPDATE forecast_run SET status=:status,finished_at=:now,error=:error
                WHERE id=:run_id AND status='running' AND product<>'all' RETURNING id"""), {'status': status, 'now': datetime.now(UTC), 'error': message, 'run_id': self.run_id})
            if result.rowcount != 1:
                raise RuntimeError("Run is no longer running")
            if error is None:
                from prophet.services.releases.publication import publish_run
                publication = await publish_run(session, self.run_id)
                if publication is None:
                    raise RuntimeError('Completed run was not eligible for publication')
                await session.execute(text("""UPDATE forecast_run
                    SET provenance=jsonb_set(provenance,'{publication}',:publication)
                    WHERE id=:run_id""").bindparams(bindparam('publication', type_=JSONB)),
                    {'run_id': self.run_id, 'publication': publication.model_dump(mode='json')})
                return publication
