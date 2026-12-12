"""Store immutable source files in S3."""
from contextlib import contextmanager, nullcontext
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import boto3
from botocore.client import BaseClient
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from common.config import get_config
from common.schemas.files import FileReference

IMMUTABLE_CACHE = "public, max-age=31536000, immutable"
s3_client = None


def bucket_name(role: str) -> str:
    return get_config().storage.buckets[role].name


def get_s3_client() -> BaseClient:
    """Return the configured S3 client."""
    global s3_client
    
    if s3_client is None:
        s3_conf = get_config().s3
        if not (s3_conf.endpoint and s3_conf.key and s3_conf.secret):
            raise RuntimeError("S3 access not configured")

        s3_client = boto3.client(
            "s3",
            endpoint_url=s3_conf.endpoint,
            aws_access_key_id=s3_conf.key,
            aws_secret_access_key=s3_conf.secret,
            region_name=s3_conf.region,
            config=Config(s3={"addressing_style": "path"}),
        )
    
    return s3_client


def put_immutable_file(content: bytes | Path, bucket: str, key: str, *, content_type: str) -> datetime:
    """Create an object once and return its stored upload time."""
    return create_immutable_file(content, bucket, key, content_type=content_type)[0]


def create_immutable_file(content: bytes | Path, bucket: str, key: str, *, content_type: str) -> tuple[datetime, bool]:
    """Return the upload time and whether this call created the immutable object."""
    created = False
    client = get_s3_client()
    public = get_config().storage.is_public(bucket)
    for attempt in range(3):
        try:
            with content.open('rb') if isinstance(content, Path) else nullcontext(content) as body:
                client.put_object(Bucket=bucket, Key=key, Body=body, ContentType=content_type,
                                  CacheControl=IMMUTABLE_CACHE if public else 'private',
                                  IfNoneMatch='*')
            created = True
            break
        except ClientError as exc:
            status = exc.response.get('ResponseMetadata', {}).get('HTTPStatusCode')
            if status == 412:
                break
            if status != 409 or attempt == 2:
                raise
    return client.head_object(Bucket=bucket, Key=key)['LastModified'], created


def read_file(bucket: str, key: str, *, max_bytes: int | None = None) -> bytes:
    try:
        result = get_s3_client().get_object(Bucket=bucket, Key=key)
    except ClientError as exc:
        if exc.response.get('ResponseMetadata', {}).get('HTTPStatusCode') == 404:
            raise FileNotFoundError(key) from None
        raise
    with result['Body'] as stream:
        content = stream.read() if max_bytes is None else stream.read(max_bytes + 1)
    if max_bytes is not None and len(content) > max_bytes:
        raise ValueError('Object exceeds the size limit')
    return content


def delete_file(bucket: str, key: str) -> None:
    get_s3_client().delete_object(Bucket=bucket, Key=key)


def read_reference(reference: FileReference | dict, *, max_bytes=128 * 1024 * 1024) -> bytes:
    reference = FileReference.model_validate(reference)
    try:
        return read_file(reference.bucket, reference.key, max_bytes=max_bytes)
    except (BotoCoreError, ClientError) as exc:
        raise OSError('Object storage is unavailable') from exc


@contextmanager
def temporary_file(reference: FileReference | dict, *, max_bytes=128 * 1024 * 1024):
    reference = FileReference.model_validate(reference)
    content = read_reference(reference, max_bytes=max_bytes)
    with TemporaryDirectory(prefix='argus-object-') as directory:
        path = Path(directory) / Path(reference.key).name
        path.write_bytes(content)
        yield path
