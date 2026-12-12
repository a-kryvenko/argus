from common.config import _find_workdir


def test_installed_package_uses_explicit_workdir(monkeypatch, tmp_path):
    monkeypatch.setenv('ARGUS_WORKDIR', str(tmp_path))
    assert _find_workdir() == tmp_path


def test_config_discovery_from_nested_application_directory(monkeypatch, tmp_path):
    monkeypatch.delenv('ARGUS_WORKDIR', raising=False)
    (tmp_path / 'configs').mkdir()
    (tmp_path / 'configs/project.yaml').write_text('{}')
    nested = tmp_path / 'apps/api'
    nested.mkdir(parents=True)
    monkeypatch.chdir(nested)
    assert _find_workdir() == tmp_path


def test_storage_configuration(monkeypatch, tmp_path):
    from common import config
    monkeypatch.setattr(config, '_config', None)
    monkeypatch.setenv('ARGUS_WORKDIR', str(tmp_path))
    (tmp_path / 'configs').mkdir()
    for name in ('project.yaml', 'models_registry.yaml'):
        (tmp_path / 'configs' / name).write_text('{}')
    monkeypatch.delenv('DATA_STORAGE', raising=False)
    for key, value in {
        'S3_ENDPOINT_URL': 'https://s3.example.com', 'S3_ACCESS_KEY_ID': 'dev-key',
        'S3_SECRET_ACCESS_KEY': 'dev-secret', 'S3_REGION': 'us-east-1',
    }.items():
        monkeypatch.setenv(key, value)
    assert config.get_config().s3.model_dump() == {
        'endpoint': 'https://s3.example.com', 'key': 'dev-key',
        'secret': 'dev-secret', 'region': 'us-east-1',
    }
    assert not hasattr(config.get_config(), 'data_storage')


def test_unset_yaml_variable_names_the_missing_environment_setting(monkeypatch, tmp_path):
    import pytest
    from common.config import _load_yml_config

    config_path = tmp_path / 'project.yaml'
    config_path.write_text('project: ${ARGUS_TEST_MISSING}')
    monkeypatch.delenv('ARGUS_TEST_MISSING', raising=False)
    with pytest.raises(ValueError, match='ARGUS_TEST_MISSING'):
        _load_yml_config(config_path)


def test_project_config_requires_a_mapping(monkeypatch, tmp_path):
    import pytest
    from common import config

    monkeypatch.setattr(config, '_config', None)
    monkeypatch.setenv('ARGUS_WORKDIR', str(tmp_path))
    (tmp_path / 'configs').mkdir()
    (tmp_path / 'configs/project.yaml').write_text('[]')
    with pytest.raises(ValueError, match='valid dictionary'):
        config.get_config()


def test_debug_retains_explicit_true_environment_behavior(monkeypatch):
    from common.config import _Environment

    for raw, enabled in [('TRUE', True), ('false', False), ('release', False)]:
        monkeypatch.setenv('DEBUG', raw)
        assert _Environment().debug is enabled


def test_process_bucket_matches_go_reader_configuration(monkeypatch, tmp_path):
    from common import config

    monkeypatch.setattr(config, '_config', None)
    monkeypatch.setenv('ARGUS_WORKDIR', str(tmp_path))
    monkeypatch.setenv('S3_PUBLIC_BUCKET', 'different-bucket')
    (tmp_path / 'configs').mkdir()
    (tmp_path / 'configs/project.yaml').write_text('storage: {buckets: {public: {name: original, public: true}}}')
    (tmp_path / 'configs/models_registry.yaml').write_text('{}')
    settings = config.get_config()
    assert settings.storage.buckets['public'].name == 'different-bucket'
    assert settings.project_config['storage'] == settings.project_config.get('storage')
    assert settings.project_config['storage']['buckets']['public']['name'] == 'original'
