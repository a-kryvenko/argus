"""Publication and compatibility checks for hourly demo assets."""

import json

import pytest

from scripts.deployment.demo_archive import (
    install_hourly_archive,
    prune_hourly_archive,
    publish_hourly_archive,
)


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _write(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')


def _bundle(version):
    return {
        'schema_version': 1,
        'version': version,
        'generated_at': '2026-02-01T10:00:00Z',
        'event': {'name': 'Test event', 'starts_at': '2026-01-19T20:38:00+01:00'},
        'observation_source': 'test observations',
        'input_source': 'test inputs',
        'models': {},
        'observations': [],
        'releases': {},
    }


def test_exports_exact_utc_issues_with_gaps_and_keeps_forecast_horizon(tmp_path):
    source, output = tmp_path / 'source.json', tmp_path / 'archive'
    data = _bundle('release-1')
    point = {'valid_time': '2026-01-23T19:00:00Z', 'lead_hours': 96, 'variables': {}}
    speed = {
        'state': 'available',
        'events': [{'event_id': 'selected', 'peak_speed': 724, 'source_ids': ['archive']}],
        'points': [{'valid_time': point['valid_time'], 'speed_nominal': 724, 'extra': 42}],
        'background_model': {'raw': 'exclude from public output'},
    }
    release = {'target': 'solar-wind-speed', 'issue_time': '2026-01-19T19:00:00Z', 'horizon_hours': 96,
               'available_variables': ['v'], 'predictions': [point], 'cme_speed': speed}
    data['releases'] = {
        'solar-wind-speed': [release, {**release, 'issue_time': '2026-01-19T20:30:00Z'}],
        'dst': [],
    }
    report = {'issue_time': '2026-01-19T19:00:00Z', 'events': [{'event_id': 'selected', 'source_url': 'https://x.test'}],
              'cme_speed': speed, 'raw': 'exclude from public output'}
    data['event_releases'] = [report]
    density_release = {'issue_time': release['issue_time'], 'predictions': []}
    data['density_scenario'] = {'variants': ['jb2008_fixed'], 'releases': {'jb2008_fixed': [density_release]},
                                'observations': [], 'sources': ['exclude from public output']}
    _write(source, data)

    publish_hourly_archive(source, output)

    version = output / 'release-1'
    assert _read(output / 'current.json') == {'version': 'release-1'}
    assert _read(version / 'manifest.json')['available_variables_by_product'] == {'solar-wind-speed': ['v']}
    assert _read(version / 'density.json') == {'variants': ['jb2008_fixed'], 'observations': []}
    expected_files = {f'{offset}.json' for offset in range(-96, 73)}
    for section in ('solar-wind-speed', 'dst', 'solar-events', 'leo'):
        assert {file.name for file in (version / section).iterdir()} == expected_files

    forecast = _read(version / 'solar-wind-speed/0.json')['forecast']
    assert forecast['predictions'] == [point]
    assert forecast['horizon_hours'] == 96
    assert forecast['cme_speed'] == {
        'state': 'available',
        'events': [{'event_id': 'selected', 'peak_speed': 724}],
        'points': [{'valid_time': point['valid_time'], 'speed_nominal': 724}],
    }
    assert _read(version / 'solar-wind-speed/1.json') == {'forecast': None, 'solarEvents': None, 'densityReleases': {}}
    cme_report = _read(version / 'solar-events/0.json')['solarEvents']
    assert cme_report['events'] == [{'event_id': 'selected'}]
    assert cme_report['cme_speed'] == forecast['cme_speed']
    leo = _read(version / 'leo/0.json')
    assert leo['solarEvents'] == {'issue_time': release['issue_time'], 'events': [{'event_id': 'selected'}]}
    assert leo['densityReleases'] == {'jb2008_fixed': density_release}
    assert _read(version / 'leo/72.json')['densityReleases'] == {}


def test_retry_retains_immutable_versions_and_rejects_rewrites(tmp_path):
    source, output = tmp_path / 'source.json', tmp_path / 'archive'
    _write(source, _bundle('release-1'))
    publish_hourly_archive(source, output)
    publish_hourly_archive(source, output)

    _write(source, _bundle('release-2'))
    publish_hourly_archive(source, output)
    _write(source, {**_bundle('release-1'), 'input_source': 'changed content'})
    with pytest.raises(ValueError, match='contents changed for version release-1'):
        publish_hourly_archive(source, output)

    assert _read(output / 'current.json') == {'version': 'release-2'}
    assert _read(output / 'release-1/manifest.json')['input_source'] == 'test inputs'


def test_fast_l1_updates_only_matching_future_bins_after_simulated_publication(tmp_path):
    source, prepared, installed = (tmp_path / name for name in ('source.json', 'prepared', 'installed'))
    data = _bundle('fast-replay')
    kp = {'continuous': None, 'binary': [{'threshold': 5, 'probability': .04}]}
    ap = {'continuous': {'q10': 3, 'q50': 7, 'q90': 15}, 'binary': []}
    target = {'valid_time': '2026-01-19T21:00:00Z', 'lead_hours': 2, 'variables': {'kp': kp, 'ap': ap}}
    later = {**target, 'valid_time': '2026-01-20T00:00:00Z', 'lead_hours': 5}
    data['releases']['geomagnetic-activity'] = [
        {'target': 'geomagnetic-activity', 'issue_time': f'2026-01-19T{hour:02}:00:00Z',
         'available_variables': ['kp', 'ap'], 'horizon_hours': 48, 'predictions': [
             {**point, 'lead_hours': point['lead_hours'] + 19 - hour} for point in (target, later)
             if point['lead_hours'] + 19 - hour > 0]}
        for hour in range(18, 22)
    ]
    updated = {'kp': {**kp, 'binary': [{'threshold': 5, 'probability': .25}]},
               'ap': {**ap, 'continuous': {'q10': 6, 'q50': 27, 'q90': 67}}}
    front = {'front_time': '2026-01-19T18:54:00Z', 'trigger_time': '2026-01-19T18:58:00Z',
             'available_at': '2026-01-19T19:14:20Z', 'estimated_arrival': '2026-01-19T20:00:00Z',
             'predictions': [{'valid_time': '2026-01-19T22:00:00+01:00', 'variables': updated}]}
    data['fast_l1'] = {'model': 'fast', 'sha256': 'a' * 64, 'receipt_delay_minutes': 15, 'fronts': [front]}
    _write(source, data)

    publish_hourly_archive(source, prepared)
    install_hourly_archive(prepared, installed)

    section = installed / 'fast-replay/geomagnetic-activity'
    before = _read(section / '-1.json')
    assert 'l1Front' not in before
    assert before['forecast']['predictions'][0]['variables'] == target['variables']
    now = _read(section / '0.json')
    assert now['forecast']['issue_time'] == '2026-01-19T19:00:00Z'
    assert now['forecast']['predictions'] == [{**target, 'update_issued_at': front['available_at'], 'variables': updated}, later]
    assert now['l1Front']['front_time'] == front['front_time']
    assert now['l1Front']['receipt_delay_minutes'] == 15
    assert now['l1Front']['update_issued_at'] == front['available_at']
    assert _read(section / '1.json')['forecast']['predictions'][0]['variables'] == updated
    expired = _read(section / '2.json')
    assert 'update_issued_at' not in expired['l1Front']
    assert expired['forecast']['predictions'][0]['variables'] == later['variables']


def test_install_rejects_incomplete_new_version_and_leaves_existing_archive(tmp_path):
    source, prepared, output = tmp_path / 'source.json', tmp_path / 'upload', tmp_path / 'archive'
    _write(source, _bundle('release-1'))
    publish_hourly_archive(source, prepared)
    install_hourly_archive(prepared, output)

    _write(source, _bundle('release-2'))
    publish_hourly_archive(source, prepared)
    (prepared / 'release-2/solar-events/72.json').unlink()
    with pytest.raises(ValueError, match='one file per hour: solar-events'):
        install_hourly_archive(prepared, output)

    assert _read(output / 'current.json') == {'version': 'release-1'}
    assert (output / 'release-1/solar-events/72.json').is_file()
    assert not (output / 'release-2').exists()


def test_install_preserves_gic_in_geomagnetic_replay(tmp_path):
    source, prepared, installed = (tmp_path / name for name in ('source.json', 'prepared', 'installed'))
    data = _bundle('gic-replay')
    data['replay_offsets'] = [-1, 0]
    data['releases']['geomagnetic-activity'] = []
    gic = {
        'outlook': {'status': 'available', 'thresholdA': 1.0, 'rows': [
            {'start': '2026-01-19T21:00:00Z', 'end': '2026-01-20T00:00:00Z', 'probability': 0.25},
        ], 'peak': None},
        'currentA': 0.21,
        'currentAt': '2026-01-19T19:37:00Z',
    }
    data['gic'] = {'issues': {'0': gic}}
    _write(source, data)

    publish_hourly_archive(source, prepared)
    install_hourly_archive(prepared, installed)

    version = installed / 'gic-replay'
    assert _read(installed / 'current.json') == {'version': 'gic-replay'}
    assert _read(version / 'geomagnetic-activity/0.json')['gic'] == gic
    assert 'gic' not in _read(version / 'geomagnetic-activity/-1.json')


def test_rejects_version_paths_without_writing_a_pointer(tmp_path):
    source, output = tmp_path / 'source.json', tmp_path / 'archive'
    _write(source, _bundle('../outside'))
    with pytest.raises(ValueError, match='Invalid demo archive version'):
        publish_hourly_archive(source, output)
    assert not (output / 'current.json').exists()


def test_pruning_keeps_live_and_preceding_builds_and_leaves_staging(tmp_path):
    source, output = tmp_path / 'source.json', tmp_path / 'archive'
    oldest, previous, current, orphan = [f'2026010{day}T000000000000Z' for day in range(1, 5)]
    for version in (oldest, previous, current):
        _write(source, {**_bundle(version), 'replay_offsets': [-1, 2]})
        publish_hourly_archive(source, output)
    for name in ('.demo-interrupted', 'keep-me', orphan):
        (output / name).mkdir()
    link = output / '20260105T000000000000Z'
    link.symlink_to(output / 'keep-me', target_is_directory=True)

    kept, removed = prune_hourly_archive(output)

    assert kept == {previous, current}
    assert removed > 0
    assert {path.name for path in output.iterdir()} == {
        previous, current, 'current.json', '.publish.lock', '.demo-interrupted', 'keep-me', link.name,
    }
    assert _read(output / current / 'manifest.json')['replay_offsets'] == [-1, 2]
    assert {path.name for path in (output / current / 'leo').iterdir()} == {
        '-1.json', '0.json', '1.json', '2.json',
    }
    install_hourly_archive(output, tmp_path / 'installed')
