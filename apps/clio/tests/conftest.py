import asyncio
import io
import shutil
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from botocore.exceptions import ClientError
from common import config
from common.data import datamanager
from common.db import session as database_session
from common.db.session import connection_options
from sqlalchemy import create_engine, select
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

from tests.support.database import ROOT, database

__all__ = ['database']


@pytest.fixture
def anyio_backend():
    return 'asyncio'


@pytest.fixture
def project_config(tmp_path, monkeypatch):
    directory = tmp_path / 'configs'
    directory.mkdir(exist_ok=True)
    for name in ('project.yaml', 'models_registry.yaml'):
        shutil.copyfile(ROOT / 'configs' / name, directory / name)
    monkeypatch.setenv('ARGUS_WORKDIR', str(tmp_path))
    monkeypatch.setattr(config, '_config', None)


@pytest.fixture
def clio_database(database, project_config, monkeypatch):
    _, urls, _ = database
    url = make_url(urls['clio']).set(drivername='postgresql+psycopg')
    arguments = {'connect_args': connection_options('clio'), 'poolclass': NullPool}
    engine = create_engine(url, **arguments)
    # Integration tests can use independent loops to verify worker entry points.
    async_engine = create_async_engine(url, **arguments)
    monkeypatch.setitem(database_session._engines, 'clio', async_engine)
    monkeypatch.delitem(database_session._session_factories, 'clio', raising=False)
    try:
        yield engine, async_engine
    finally:
        database_session._session_factories.pop('clio', None)
        asyncio.run(async_engine.dispose())
        engine.dispose()


@pytest.fixture
def file_database(clio_database, object_store):
    from clio.db.models.donki_poll_status import DonkiPollStatus
    from clio.db.models.file import File
    from clio.db.models.file_observation import FileObservation
    from clio.db.models.measurement import Measurement
    from clio.db.models.solar_wind_events import DonkiPoll, EnlilArrival, SolarWindEvent

    engine, _ = clio_database
    with engine.begin() as connection:
        connection.exec_driver_sql('CREATE SCHEMA clio')
        for model in (File, FileObservation, Measurement, DonkiPollStatus, DonkiPoll, SolarWindEvent, EnlilArrival):
            model.__table__.create(connection)
    return engine


@pytest.fixture
def object_store(monkeypatch, tmp_path):
    monkeypatch.setenv('S3_PUBLIC_BASE_URL', 'https://media.example.test')
    objects, clock = {}, [datetime(2026, 11, 2, 10, 30, tzinfo=UTC)]
    def put(**kwargs):
        location = kwargs['Bucket'], kwargs['Key']
        if kwargs.get('IfNoneMatch') == '*' and location in objects:
            raise ClientError({'Error': {'Code': 'PreconditionFailed'}, 'ResponseMetadata': {'HTTPStatusCode': 412}}, 'PutObject')
        body = kwargs['Body'].read() if hasattr(kwargs['Body'], 'read') else kwargs['Body']
        objects[location] = (body, clock[0], kwargs['ContentType'])
        return {}
    def get(Bucket, Key):
        if (Bucket, Key) not in objects:
            raise ClientError({'Error': {'Code': 'NoSuchKey'}, 'ResponseMetadata': {'HTTPStatusCode': 404}}, 'GetObject')
        return {'Body': io.BytesIO(objects[Bucket, Key][0])}
    client = Mock()
    client.put_object.side_effect = put
    client.head_object.side_effect = lambda Bucket, Key: {'LastModified': objects[Bucket, Key][1]}
    client.get_object.side_effect = get
    client.delete_object.side_effect = lambda Bucket, Key: objects.pop((Bucket, Key), None)
    monkeypatch.setattr(datamanager, 's3_client', client)
    return SimpleNamespace(objects=objects, client=client, clock=clock, root=tmp_path, put=put)


@pytest.fixture
def storage(file_database, object_store):
    from clio.db.models.file import File

    engine = file_database
    def registered_files(*, id=None):
        statement = select(File.__table__)
        if id is not None:
            statement = statement.where(File.id == id)
        with engine.connect() as connection:
            rows = connection.execute(statement).mappings().all()
        return [dict(row) for row in rows]
    return SimpleNamespace(**vars(object_store), engine=engine, files=registered_files)


@pytest.fixture
def scientific_source(monkeypatch):
    import hashlib

    import numpy as np
    from astropy.io import fits
    from clio.providers import sdo as provider
    slot = datetime(2026, 11, 2, 10, tzinfo=UTC)
    now = datetime(2026, 11, 2, 10, 30, tzinfo=UTC)
    image = np.full((1024, 1024), 4., np.float32)
    image[:2, :2] = np.nan
    header = fits.Header({'CRPIX1': 512.5, 'CDELT1': 2., 'DATE-OBS': slot.isoformat().replace('+00:00', ''),
                          'INSTRUME': 'AIA', 'WAVELNTH': 171, 'QUALITY': 0})
    output = io.BytesIO()
    fits.writeto(output, image, header)
    content = output.getvalue()
    download = Mock(return_value=(image, {'channel': '171', 'header': dict(header), 'source': 'https://example.test/aia.fits',
        'sha256': hashlib.sha256(content).hexdigest(), 'observed_at': slot.isoformat(), 'available_at': now.isoformat()}, content))
    def download_file(url, path):
        _, metadata, original = download()
        if metadata['observed_at'] == slot.isoformat():
            path.write_bytes(original)
        else:
            with fits.open(io.BytesIO(original)) as hdus:
                hdus[0].header['DATE-OBS'] = metadata['observed_at'].replace('+00:00', '')
                hdus.writeto(path)
    monkeypatch.setattr(provider, 'download_file', download_file)
    return SimpleNamespace(content=content, download=download, image=image, slot=slot, now=now)
