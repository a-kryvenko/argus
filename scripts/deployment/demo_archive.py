"""Publish the historical demo as versioned hourly JSON files."""

import argparse
import errno
import fcntl
import filecmp
import json
import re
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

_LEGACY_OFFSETS = [-96, 72]
_VERSION = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,127}')
_BUILD_VERSION = re.compile(r'[0-9]{8}T[0-9]{12}Z')
_PRODUCT = re.compile(r'[a-z0-9][a-z0-9-]{0,127}')
_SCENARIOS = {'solar-events', 'leo'}
_METADATA_FIELDS = ('generated_at', 'event', 'observation_source', 'input_source', 'models')
_FORECAST_FIELDS = ('target', 'issue_time', 'horizon_hours', 'available_variables', 'predictions', 'meta')
_DENSITY_FIELDS = (
    'schema_version', 'status', 'spacecraft', 'reference', 'policy', 'variants', 'observations',
    'density_metrics', 'scores', 'journal', 'events', 'limitations',
)


def _object(value: Any, label: str) -> dict:
    if not isinstance(value, dict):
        # Invalid archive content is consistently reported as a value error.
        raise ValueError(f'{label} must be an object')  # noqa: TRY004
    return value


def _array(value: Any, label: str) -> list:
    if not isinstance(value, list):
        raise ValueError(f'{label} must be an array')  # noqa: TRY004
    return value


def _timestamp(value: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError('Demo timestamps must be strings with a time zone')  # noqa: TRY004
    iso_time = value[:-1] + '+00:00' if value.endswith('Z') else value
    instant = datetime.fromisoformat(iso_time)
    if instant.tzinfo is None:
        raise ValueError(f'Demo timestamp is missing a time zone: {value}')
    return instant.astimezone(timezone.utc)  # noqa: UP017 - Deployment also uses system Python 3.10.


def _version(data: dict) -> str:
    version = data.get('version')
    if not isinstance(version, str) or not _VERSION.fullmatch(version) or version == 'current.json':
        raise ValueError('Invalid demo archive version')
    return version


def _replay_offsets(data: dict) -> range:
    bounds = data.get('replay_offsets', _LEGACY_OFFSETS)
    if (not isinstance(bounds, list) or len(bounds) != 2
            or any(type(bound) is not int for bound in bounds) or not bounds[0] <= 0 <= bounds[1]):
        raise ValueError('Invalid demo replay offsets')
    return range(bounds[0], bounds[1] + 1)


def _product(name: str) -> str:
    if not _PRODUCT.fullmatch(name) or name in _SCENARIOS:
        raise ValueError(f'Invalid demo product: {name}')
    return name


def _pick(data: dict, *fields: str) -> dict:
    return {field: data[field] for field in fields if field in data}


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False), encoding='utf-8')


def _releases_by_time(items: Any, label: str) -> dict[datetime, dict]:
    releases = {}
    for item in _array(items, label):
        release = _object(item, label)
        releases.setdefault(_timestamp(release.get('issue_time')), release)
    return releases


def _speed_scenario(value: dict) -> dict:
    return {
        **_pick(value, 'integrated_into_speed', 'state', 'as_of', 'scenario_kind'),
        'events': [_pick(event, 'event_id', 'peak_speed', 'arrival_at') for event in value['events']],
        'points': [
            _pick(point, 'valid_time', 'speed_background', 'speed_nominal', 'speed_early', 'speed_late',
                  'scenario_lower', 'scenario_upper', 'speed_integrated')
            for point in value['points']
        ],
    }


def _forecast(release: dict | None) -> dict | None:
    if release is None:
        return None
    result = _pick(release, *_FORECAST_FIELDS)
    if 'cme_speed' in release:
        speed = release['cme_speed']
        result['cme_speed'] = _speed_scenario(speed) if speed is not None else None
    return result


def _event_report(report: dict | None, *, include_speed: bool) -> dict | None:
    if report is None:
        return None
    result = {
        'issue_time': report['issue_time'],
        'events': [_pick(event, 'event_id', 'status', 'available_at', 'arrival_at') for event in report['events']],
    }
    if include_speed and report.get('cme_speed') is not None:
        result['cme_speed'] = _speed_scenario(report['cme_speed'])
    return result


def _issue(*, forecast: dict | None = None, events: dict | None = None,
           density: dict | None = None, l1_front: dict | None = None, gic: dict | None = None) -> dict:
    issue = {'forecast': forecast, 'solarEvents': events, 'densityReleases': density if density is not None else {}}
    if l1_front is not None:
        issue['l1Front'] = l1_front
    if gic is not None:
        issue['gic'] = gic
    return issue


def _project_fast_l1(forecast: dict | None, fronts: list[tuple[datetime, dict]],
                     replay_now: datetime, receipt_delay: int) -> tuple[dict | None, dict | None]:
    known = [(available, front) for available, front in fronts if available <= replay_now]
    if not known:
        return forecast, None

    latest_front = known[-1][1]
    context = _pick(latest_front, 'front_time', 'trigger_time', 'available_at', 'estimated_arrival')
    context['receipt_delay_minutes'] = receipt_delay
    latest_update = next((front for _, front in reversed(known) if front['predictions']), None)
    if forecast is None or latest_update is None:
        return forecast, context

    # Match the live projection. The latest published Kp/ap release replaces only matching future bins.
    values = {_timestamp(point['valid_time']): point['variables'] for point in latest_update['predictions']}
    update_time = latest_update['available_at']
    predictions = []
    for point in forecast['predictions']:
        valid = _timestamp(point['valid_time'])
        replacement = values.get(valid) if valid > replay_now else None
        if replacement is not None and all(point['variables'].get(variable) is not None and replacement.get(variable) is not None
                                           for variable in ('kp', 'ap')):
            point = {**point, 'update_issued_at': update_time,
                     'variables': {**point['variables'], 'kp': replacement['kp'], 'ap': replacement['ap']}}
            context['update_issued_at'] = update_time
        predictions.append(point)
    return {**forecast, 'predictions': predictions}, context


def _product_variables(releases: dict[datetime, dict], product: str) -> list[str]:
    variables: dict[str, None] = {}
    for release in releases.values():
        available = _array(release.get('available_variables'), f'{product} available variables')
        if not all(isinstance(variable, str) for variable in available):
            raise ValueError(f'{product} available variables must be strings')
        variables.update(dict.fromkeys(available))
    return list(variables)


def _build_version(bundle: dict, output: Path, version: str) -> None:
    if type(bundle.get('schema_version')) is not int or bundle['schema_version'] != 1:
        raise ValueError('Unsupported demo bundle schema')
    if not all(field in bundle for field in _METADATA_FIELDS):
        raise ValueError('Demo bundle metadata is incomplete')

    event = _object(bundle['event'], 'Demo event')
    # T0 is the storm marker. Releases are indexed by the exact top-of-hour issue time.
    event_time = _timestamp(event.get('starts_at'))
    origin = event_time.replace(minute=0, second=0, microsecond=0)
    timeline = {offset: origin + timedelta(hours=offset) for offset in _replay_offsets(bundle)}
    releases = _object(bundle.get('releases'), 'Demo forecast releases')
    observations = _array(bundle.get('observations'), 'Demo observations')
    events = _releases_by_time(bundle.get('event_releases', []), 'Demo CME releases')
    fast_l1 = bundle.get('fast_l1')
    if fast_l1 is not None:
        fast_l1 = _object(fast_l1, 'Demo Fast L1')
        fronts = [(_timestamp(front['available_at']), front) for front in _array(fast_l1['fronts'], 'Demo L1 fronts')]
        fronts.sort(key=lambda entry: entry[0])

    gic = bundle.get('gic', {}).get('issues', {})
    output.mkdir()
    available = {}
    for name, items in releases.items():
        product = _product(name)
        product_dir = output / product
        product_dir.mkdir()
        by_time = _releases_by_time(items, f'{product} releases')
        if by_time:
            available[product] = _product_variables(by_time, product)
        for offset, instant in timeline.items():
            forecast = _forecast(by_time.get(instant))
            l1_front = None
            if product == 'geomagnetic-activity' and fast_l1 is not None:
                forecast, l1_front = _project_fast_l1(forecast, fronts, event_time + timedelta(hours=offset),
                                                     fast_l1['receipt_delay_minutes'])
            _write_json(product_dir / f'{offset}.json', _issue(
                forecast=forecast, l1_front=l1_front,
                gic=gic.get(str(offset)) if product == 'geomagnetic-activity' else None,
            ))

    density = bundle.get('density_scenario')
    density_by_variant = {}
    if density is not None:
        density = _object(density, 'Demo density scenario')
        density_releases = _object(density.get('releases'), 'Demo density releases')
        for variant in _array(density.get('variants'), 'Demo density variants'):
            density_by_variant[variant] = _releases_by_time(density_releases.get(variant, []), f'{variant} releases')
        _write_json(output / 'density.json', _pick(density, *_DENSITY_FIELDS))

    solar_dir, leo_dir = output / 'solar-events', output / 'leo'
    solar_dir.mkdir()
    leo_dir.mkdir()
    for offset, instant in timeline.items():
        report = events.get(instant)
        _write_json(solar_dir / f'{offset}.json', _issue(events=_event_report(report, include_speed=True)))
        selected_density = {
            variant: release for variant, by_time in density_by_variant.items()
            if (release := by_time.get(instant)) is not None
        }
        _write_json(leo_dir / f'{offset}.json',
                    _issue(events=_event_report(report, include_speed=False), density=selected_density))

    _write_json(output / 'observations.json', observations)
    _write_json(output / 'manifest.json', {
        **_pick(bundle, *_METADATA_FIELDS, 'replay_offsets'),
        'schema_version': 1,
        'version': version,
        'available_variables_by_product': available,
        'density_scenario_available': density is not None,
    })


def _validate_version(directory: Path, version: str) -> None:
    components = {path.name: path for path in directory.iterdir()}
    if any(path.is_symlink() for path in components.values()):
        raise ValueError('Demo version must contain regular files and directories')
    manifest = _object(_read_json(directory / 'manifest.json'), 'Demo manifest')
    if manifest.get('schema_version') != 1 or _version(manifest) != version:
        raise ValueError('Demo manifest does not match the archive version')
    if not all(field in manifest for field in _METADATA_FIELDS):
        raise ValueError('Demo manifest metadata is incomplete')
    hour_files = {f'{offset}.json' for offset in _replay_offsets(manifest)}

    metadata_files = {'manifest.json', 'observations.json'}
    if manifest.get('density_scenario_available') is True:
        metadata_files.add('density.json')
    available = _object(manifest.get('available_variables_by_product'), 'Demo product availability')
    expected = {_product(name) for name in available} | metadata_files | _SCENARIOS
    if not expected <= components.keys():
        raise ValueError('Demo version is missing published files')
    for name in components.keys() - metadata_files:
        if name not in _SCENARIOS:
            _product(name)
        product_dir = components[name]
        if not product_dir.is_dir():
            raise ValueError(f'Demo section is not a directory: {name}')
        paths = list(product_dir.iterdir())
        if hour_files != {path.name for path in paths} or any(not path.is_file() or path.is_symlink() for path in paths):
            raise ValueError(f'Demo section must have one file per hour: {name}')
        optional = {'l1Front', 'gic'} if name == 'geomagnetic-activity' else set()
        for path in paths:
            data = _object(_read_json(path), f'Demo hour {name}/{path.name}')
            if data.keys() - optional != {'forecast', 'solarEvents', 'densityReleases'}:
                raise ValueError(f'Invalid demo hour {name}/{path.name}')
    _array(_read_json(directory / 'observations.json'), 'Demo observations')
    if 'density.json' in metadata_files:
        _object(_read_json(directory / 'density.json'), 'Demo density scenario')


def _same_version(staged: Path, installed: Path) -> bool:
    left = {path.relative_to(staged) for path in staged.rglob('*')}
    right = {path.relative_to(installed) for path in installed.rglob('*')}
    return left == right and all(
        not (installed / path).is_symlink()
        and ((staged / path).is_dir() and (installed / path).is_dir()
             or filecmp.cmp(staged / path, installed / path, shallow=False))
        for path in left
    )


def _activate_version(stage: Path, destination: Path, version: str) -> None:
    staged = stage / version
    installed = destination / version
    try:
        staged.rename(installed)
    except OSError as error:
        if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
            raise
        if not installed.is_dir() or installed.is_symlink() or not _same_version(staged, installed):
            raise ValueError(f'Demo archive contents changed for version {version}') from error

    # The pointer only changes after all files for the version are in place.
    pointer = stage / 'current.json'
    _write_json(pointer, {'version': version})
    pointer.replace(destination / 'current.json')


def publish_hourly_archive(source_bundle: Path, destination: Path) -> str | None:
    """Export all replay hours from a schema-1 demo bundle and switch the current version."""
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / '.publish.lock').open('a') as lock:
        # Also serialize reading the source pointer, so a slower exporter cannot publish an older snapshot.
        fcntl.flock(lock, fcntl.LOCK_EX)
        bundle = _object(_read_json(source_bundle), 'Demo bundle')
        version = _version(bundle)
        try:
            previous = _version(_object(_read_json(destination / 'current.json'), 'Demo archive pointer'))
        except (FileNotFoundError, ValueError):
            previous = None
        with TemporaryDirectory(prefix='.demo-', dir=destination) as directory:
            stage = Path(directory)
            try:
                _build_version(bundle, stage / version, version)
            except (KeyError, TypeError) as error:
                raise ValueError(f'Invalid demo bundle: {error}') from error
            _activate_version(stage, destination, version)
        return previous


def prune_hourly_archive(destination: Path, *, previous: str | None = None) -> tuple[set[str], int]:
    """Keep the live archive and the most recent preceding build."""
    with (destination / '.publish.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        current = _version(_object(_read_json(destination / 'current.json'), 'Demo archive pointer'))
        if not (destination / current).is_dir() or (destination / current).is_symlink():
            raise ValueError(f'Missing demo archive version {current}')
        versions = {
            path.name: path for path in destination.iterdir()
            if _BUILD_VERSION.fullmatch(path.name) and not path.is_symlink() and path.is_dir()
        }
        keep = {current}
        if previous is None or previous == current:
            previous = max((version for version in versions if version < current), default=None)
        if previous is not None:
            keep.add(previous)
        removed = 0
        for version in versions.keys() - keep:
            path = versions[version]
            removed += sum(entry.stat().st_size for entry in path.rglob('*')
                           if not entry.is_symlink() and entry.is_file())
            shutil.rmtree(path)
        return keep, removed


def install_hourly_archive(source_archive: Path, destination: Path) -> None:
    """Install the current version from a prepared archive and retain older versions."""
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / '.publish.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        pointer = _object(_read_json(source_archive / 'current.json'), 'Demo archive pointer')
        version = _version(pointer)
        source = source_archive / version
        if not source.is_dir() or source.is_symlink():
            raise ValueError(f'Missing demo archive version {version}')
        with TemporaryDirectory(prefix='.demo-', dir=destination) as directory:
            stage = Path(directory)
            shutil.copytree(source, stage / version, symlinks=True)
            _validate_version(stage / version, version)
            _activate_version(stage, destination, version)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source_bundle', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    try:
        publish_hourly_archive(args.source_bundle, args.destination)
    except (OSError, ValueError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
