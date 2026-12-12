import os
import re
from pathlib import Path

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, TypeAdapter, field_validator, model_validator
from pydantic_settings import BaseSettings

_config = None
_VARIABLE = re.compile(r'\$\{([A-Za-z_][A-Za-z_0-9]*)\}|\$([A-Za-z_][A-Za-z_0-9]*)')


class Bucket(BaseModel):
    name: str = Field(min_length=1)
    public: bool


class StorageConfig(BaseModel):
    buckets: dict[str, Bucket] = Field(default_factory=dict)

    @model_validator(mode='after')
    def unique_names(self):
        names = [bucket.name for bucket in self.buckets.values()]
        if len(set(names)) != len(names):
            raise ValueError('Storage bucket names must be distinct')
        return self

    def is_public(self, name: str) -> bool:
        return any(bucket.name == name and bucket.public for bucket in self.buckets.values())


class S3Settings(BaseSettings):
    endpoint: str = Field('', validation_alias='S3_ENDPOINT_URL')
    key: str = Field('', validation_alias='S3_ACCESS_KEY_ID')
    secret: str = Field('', validation_alias='S3_SECRET_ACCESS_KEY', repr=False)
    region: str = Field('auto', validation_alias='S3_REGION')


class _Environment(BaseSettings):
    debug: bool = False
    sentry_collect_point: str | None = None
    s3_public_bucket: str = ''

    @field_validator('debug', mode='before')
    @classmethod
    def parse_debug(cls, value: str | bool) -> bool:
        return value.lower() == 'true' if isinstance(value, str) else value


class _CommonConfig(BaseModel):
    debug: bool
    sentry_collect_point: str | None
    workdir: Path
    data_root: Path
    config_root: Path
    project_config: dict
    storage: StorageConfig
    models_registry: dict
    s3: S3Settings


def load_project_config(path: Path | None = None) -> dict:
    """Validate project policy using the process environment."""
    if path is None:
        path = _find_workdir() / 'configs' / 'project.yaml'
    return TypeAdapter(dict[str, object]).validate_python(_load_yml_config(path))


def get_config() -> _CommonConfig:
    global _config

    if _config is None:
        workdir = _find_workdir()
        config_root = workdir / 'configs'

        load_dotenv(workdir / '.env')
        if (workdir / '.env.local').is_file():
            load_dotenv(workdir / '.env.local', override=True)

        environment = _Environment()
        project = load_project_config(config_root / 'project.yaml')
        storage = StorageConfig.model_validate(project.get('storage', {}))
        if public_bucket := environment.s3_public_bucket:
            storage = StorageConfig.model_validate({
                'buckets': {**storage.buckets, 'public': Bucket(name=public_bucket, public=True)},
            })
        _config = _CommonConfig(
            debug=environment.debug,
            sentry_collect_point=environment.sentry_collect_point,
            workdir=workdir,
            data_root=workdir / 'data',
            config_root=config_root,
            project_config=project,
            storage=storage,
            models_registry=_load_yml_config(config_root / 'models_registry.yaml'),
            s3=S3Settings(),
        )

    return _config


def _load_yml_config(path: Path):
    def expand(match: re.Match[str]) -> str:
        name = match[1] or match[2]
        try:
            return os.environ[name]
        except KeyError:
            raise ValueError(f'{path}: unset environment variable {name}') from None

    return yaml.safe_load(_VARIABLE.sub(expand, path.read_text()))


def _find_workdir() -> Path:
    configured = os.getenv('ARGUS_WORKDIR')
    if configured:
        return Path(configured).expanduser().resolve()
    for candidate in (Path.cwd(), *Path.cwd().parents):
        if (candidate / 'configs' / 'project.yaml').is_file():
            return candidate
    raise RuntimeError('Set ARGUS_WORKDIR to the application configuration directory')
