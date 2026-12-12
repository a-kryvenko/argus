"""Store immutable gzip forecast artifacts under their run identifiers."""
import gzip
import io
from uuid import UUID

from botocore.exceptions import BotoCoreError, ClientError
from common.data import datamanager
from common.schemas.forecast_release import MAX_ARTIFACT_BYTES

FORECAST_ARTIFACT_BUCKET = 'argus-private'
# Allow gzip framing and compression overhead for a CSV at the read limit.
MAX_COMPRESSED_ARTIFACT_BYTES = MAX_ARTIFACT_BYTES + 1024 * 1024


class ArtifactObjectReadError(OSError):
    """The stored forecast object could not be read."""


def read_artifact_object(key: str) -> bytes:
    try:
        return datamanager.read_file(FORECAST_ARTIFACT_BUCKET, key, max_bytes=MAX_COMPRESSED_ARTIFACT_BYTES)
    except (OSError, BotoCoreError, ClientError, RuntimeError, ValueError) as exc:
        raise ArtifactObjectReadError(f'Could not read forecast artifact object {key}') from exc


def decompress_artifact(compressed: bytes) -> bytes:
    """Read the CSV within the release size limit."""
    with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as stream:
        content = stream.read(MAX_ARTIFACT_BYTES + 1)
    if len(content) > MAX_ARTIFACT_BYTES:
        raise ValueError('Forecast artifact exceeds the read contract size limit')
    return content


def create_artifact_object(
    product: str, run_id: UUID, name: str, compressed: bytes, *, verify_upload: bool = False,
) -> str:
    key = f'prophet/forecasts/{product}/{run_id}/{name}.csv.gz'
    bucket = FORECAST_ARTIFACT_BUCKET
    _, created = datamanager.create_immutable_file(compressed, bucket, key, content_type='application/gzip')
    if not created:
        metadata = datamanager.get_s3_client().head_object(Bucket=bucket, Key=key)
        if metadata['ContentLength'] != len(compressed):
            raise ValueError(f'Existing forecast artifact object has a different size: {key}')
    if (not created or verify_upload) and datamanager.read_file(bucket, key, max_bytes=len(compressed)) != compressed:
        raise ValueError(f'Forecast artifact object has different content: {key}')
    return key
