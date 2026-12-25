import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pytest
from forecast.event_inputs import EventInputs, SolarWindEvent, SourcePoll
from forecast.inputs import ForecastInputs
from forecast.observation import Observation
from prophet.schemas.forecast_release import ForecastArtifact, ForecastRelease
from prophet.services.events.arrival import forecast_events as forecast
from prophet.services.generation.calculation import (
    CalculationRequest,
    calculate_product,
)

NOW = datetime(2026, 10, 13, 12, 5, tzinfo=UTC)


def poll(endpoint, rows, received=NOW):
    return SourcePoll(endpoint=endpoint, received_at=received,
        sha256=hashlib.sha256(json.dumps(rows).encode()).hexdigest(),
        request_start=NOW-timedelta(days=30), request_end=NOW+timedelta(days=1), records=rows)


def simulation(ids=('cme1',), arrival='2026-10-14T12:00Z', completed='2026-10-13T10:00Z', link='run1'):
    return {'cmeInputs': [{'CMEID': i} for i in ids], 'link': link,
                'modelCompletionTime': completed, 'estimatedShockArrivalTime': arrival,
                'estimatedDuration': 20, 'isEarthGB': True, 'isEarthMinorImpact': False}


def source(*polls):
    # Exercise the forecast independently of raw provider parsing.
    events = []
    for p in polls:
        if p.endpoint == 'WSAEnlilSimulations':
            for row in p.records:
                events.append(SolarWindEvent(event_id='cme1', kind='cme', status='predicted_hit',
                    source='DONKI/WSA-ENLIL', source_ids=['cme1'], available_at=p.received_at,
                    model_completed_at=datetime.fromisoformat(row['modelCompletionTime']),
                    arrival_at=datetime.fromisoformat(row['estimatedShockArrivalTime']),
                    arrival_target='Earth', observed_at=NOW-timedelta(hours=4), initial_speed_km_s=900))
    return EventInputs(read_at=NOW, polls=list(polls), events=events)


def test_empty_report_publishes_through_existing_release_contract():
    inputs = ForecastInputs(as_of=NOW, read_at=NOW, observations=Observation(points=[]), solar_wind_events=source())
    artifacts = calculate_product(CalculationRequest('solar-wind-events', inputs, Path('/unused'), {}))
    artifact = artifacts[0]
    validated = ForecastArtifact(name=artifact.name, csv_text=artifact.content.decode(),
        sha256=hashlib.sha256(artifact.content).hexdigest(), row_count=artifact.row_count,
        columns=artifact.columns, model_info=artifact.model_info)
    release = ForecastRelease(release_id=uuid4(), run_id=uuid4(), product='solar-wind-events',
        published_at=NOW, issue_time=NOW, artifacts=[validated])
    assert release.issue_time == NOW  # Minute precision, no hourly flooring.
    report = forecast(inputs)
    assert report.events == [] and report.source_status['CME']['state'] == 'unavailable'
    assert report.l1_detections == []


def test_empty_successful_feed_is_distinct_from_missing_or_stale_feed():
    inputs = ForecastInputs(as_of=NOW, read_at=NOW, observations=Observation(points=[]),
        solar_wind_events=source(poll('CME', []), poll('HSS', [], NOW-timedelta(hours=2))))
    report = forecast(inputs)
    assert report.source_status['CME']['state'] == 'available'
    assert report.source_status['HSS']['state'] == 'stale'
    assert report.source_status['IPS']['state'] == 'unavailable'


def test_normalized_source_metadata_needs_no_raw_records():
    snapshot = EventInputs(schema_version=2, read_at=NOW, events=[], enlil_arrivals=[],
        polls=[poll('CME', []).model_copy(update={'record_count': 7})])
    wire = snapshot.model_dump(mode='json')
    assert 'records' not in wire['polls'][0]
    inputs = ForecastInputs(as_of=NOW, read_at=NOW, observations=Observation(points=[]),
        solar_wind_events=EventInputs.model_validate(wire))
    report = forecast(inputs)
    assert report.source_status['CME']['state'] == 'available'
    assert report.source_status['CME']['record_count'] == 7
    assert 'NOAA_ENLIL_profiles' not in report.source_status


def test_event_inputs_require_no_normalized_data_or_image_preparation(monkeypatch):
    import httpx
    from prophet.services.inputs import loader
    monkeypatch.setenv('OBSERVATIONS_URL', 'http://clio')
    monkeypatch.setenv('OBSERVATIONS_SERVICE_TOKEN', 'test-token')
    real_client = httpx.Client
    def handle(request):
        assert request.url.path == '/internal/v1/observations/solar-wind-events/inputs'
        assert not request.url.params
        assert request.headers['Authorization'] == 'Bearer test-token'
        return httpx.Response(200, json={'schema_version': 5, 'read_at': NOW.isoformat(), 'polls': []})
    monkeypatch.setattr(httpx, 'Client', lambda **kwargs: real_client(
        transport=httpx.MockTransport(handle), **kwargs))
    result = loader.read_source('events', NOW)
    assert result.read_at == NOW


def test_speed_context_failure_preserves_arrival_inputs(monkeypatch):
    import httpx
    from prophet.services.inputs import loader
    monkeypatch.setenv('OBSERVATIONS_URL','http://clio')
    monkeypatch.setenv('OBSERVATIONS_SERVICE_TOKEN','test-token')
    real=httpx.Client
    def handle(request):
        if request.url.path.endswith('/solar-wind-events/inputs'):
            return httpx.Response(200, json={'schema_version': 5, 'read_at': NOW.isoformat(), 'polls': []})
        return httpx.Response(503)
    monkeypatch.setattr(httpx, 'Client', lambda **kw: real(transport=httpx.MockTransport(handle), **kw))
    import asyncio
    def execute(target, *args, timeout_seconds, **kwargs):
        return target(*args, **kwargs)
    monkeypatch.setattr(loader, 'execute', execute)
    result = asyncio.run(loader.load_product_inputs('solar-wind-events', NOW, {}, timeout_seconds=5))
    assert result.solar_wind_events.read_at==NOW and not result.observations.points


def test_changed_model_fingerprint_disables_only_speed(tmp_path):
    from prophet.services.events.speed import calculate_speed
    models=tmp_path/'data/models';models.mkdir(parents=True)
    (models/'cme.joblib').write_bytes(b'not a valid model')
    inputs=ForecastInputs(as_of=NOW,read_at=NOW,observations=Observation(points=[]),solar_wind_events=source(poll('WSAEnlilSimulations', [])))
    result=calculate_speed(CalculationRequest('solar-wind-events',inputs,tmp_path,
        {'solar_event_speed':{'model':'cme','sha256':'a'*64}}),[])
    assert result['state']=='unavailable'
    assert result['reason']=='ValueError'


def test_CME_only_release_excludes_DBEM_and_verifies_ensemble_count():
    import csv
    import io

    from prophet.schemas.forecast_release import ForecastArtifact
    from prophet.services.events.calculation import calculate
    from pydantic import ValidationError
    inputs = ForecastInputs(as_of=NOW, read_at=NOW, observations=Observation(points=[]), solar_wind_events=source(poll('CME', [{
        'activityID': 'cme1', 'startTime': '2026-10-13T00:00Z', 'cmeAnalyses': [{
            'isMostAccurate': True, 'featureCode': 'LE', 'time21_5': '2026-10-13T03:00Z',
            'submissionTime': '2026-10-13T04:00Z', 'speed': 900, 'latitude': 0, 'longitude': 5, 'halfAngle': 45}]}])))
    artifact = calculate(inputs)[0]
    payload = {'name': artifact.name, 'csv_text': artifact.content.decode(),
        'sha256': hashlib.sha256(artifact.content).hexdigest(), 'row_count': artifact.row_count,
        'columns': artifact.columns, 'model_info': artifact.model_info}
    validated = ForecastArtifact(**payload)
    rows = list(csv.DictReader(io.StringIO(validated.csv_text)))
    assert rows[0]['cme_ensemble_count'] == '0'
    assert json.loads(rows[0]['report_json'])['cme_ensembles'] == []
    rows[0]['cme_ensemble_count'] = '1'
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=artifact.columns)
    writer.writeheader()
    writer.writerows(rows)
    text = stream.getvalue()
    payload.update(csv_text=text, sha256=hashlib.sha256(text.encode()).hexdigest())
    with pytest.raises(ValidationError, match='does not match'):
        ForecastArtifact(**payload)



def test_main_speed_scenario_reuses_baseline_and_bundled_model(tmp_path, monkeypatch):
    import csv
    import io

    import pandas as pd
    from forecast.calculation import ForecastResult
    from forecast.observation_inputs import DensityObservation, SpeedObservation
    from prophet.services.events import speed as solar_event_speed
    from prophet.services.generation import models
    from prophet.services.generation.calculation import serialize
    src=source(poll('CME',[{'activityID': 'cme1','startTime': (NOW-timedelta(hours=4)).isoformat(),
        'cmeAnalyses': [{'speed': 900,'isMostAccurate': True}]}]),
        poll('WSAEnlilSimulations',[simulation(arrival=(NOW+timedelta(hours=12)).isoformat())]))
    inputs=ForecastInputs(as_of=NOW,read_at=NOW,observations=Observation(points=[]),solar_wind_events=src,
        speed_observations=[SpeedObservation(issue_time=NOW.replace(minute=0)-timedelta(hours=h),v=400) for h in range(1,30)],
        density_observations=[DensityObservation(issue_time=NOW.replace(minute=0)-timedelta(hours=h),n=5) for h in range(1,30)])
    issue=NOW.replace(minute=0)
    frame=pd.DataFrame({'issue_time': issue,'valid_time': pd.date_range(issue+timedelta(hours=1),periods=24,freq='h'),
        'lead_hours': range(1,25),'v_q10': 350.,'v_q50': 400.,'v_q90': 450.})
    original=frame.copy()
    baseline=ForecastResult('plasma_speed_quantile',frame,{'model':'same-release-background','sha256':'b'*64})
    registry={'solar_event_speed':{'model':'argus-cme-speed-v2',
        'sha256':'9eee53f8996b044f95d523ac79fc8ca6508a7c6d29ede2fe8d9b923526b48379'}}
    request=CalculationRequest('solar-wind-speed',inputs,tmp_path,registry)
    monkeypatch.setattr(models,'load_model',lambda *a,**kw:pytest.fail('Background must not be recalculated'))
    solar_event_speed.attach_speed_outlook(request,baseline)
    pd.testing.assert_frame_equal(frame[original.columns],original)
    artifact=serialize(baseline)
    ForecastArtifact(name=artifact.name,csv_text=artifact.content.decode(),sha256=hashlib.sha256(artifact.content).hexdigest(),
        row_count=artifact.row_count,columns=artifact.columns,model_info=artifact.model_info)
    rows=list(csv.DictReader(io.StringIO(artifact.content.decode())))
    outlook=json.loads(rows[0]['cme_speed_json'])
    assert outlook['state']=='available' and len(outlook['events'])==1
    assert outlook['background_model']['model']=='same-release-background'
    assert len(outlook['points'])==24 and all(p['speed_background']==400 for p in outlook['points'])
    assert max(p['speed_nominal'] for p in outlook['points'])>400
    assert all(not row['cme_speed_json'] for row in rows[1:])
    # A scenario from another baseline must never be accepted into this release.
    outlook['points'][0]['speed_background']=399
    rows[0]['cme_speed_json']=json.dumps(outlook)
    stream=io.StringIO(); writer=csv.DictWriter(stream,fieldnames=artifact.columns);writer.writeheader();writer.writerows(rows)
    corrupted=stream.getvalue()
    with pytest.raises(ValueError,match='this release'):
        ForecastArtifact(name=artifact.name,csv_text=corrupted,sha256=hashlib.sha256(corrupted.encode()).hexdigest(),
            row_count=artifact.row_count,columns=artifact.columns,model_info=artifact.model_info)


def test_old_clio_snapshot_preserves_background_and_marks_cme_unavailable(tmp_path):
    import pandas as pd
    from forecast.calculation import ForecastResult
    from prophet.services.events.speed import attach_speed_outlook
    src = source(poll('CME', []))
    src.events = None  # Legacy Clio contract, before normalized events were supplied.
    inputs = ForecastInputs(as_of=NOW, read_at=NOW, observations=Observation(points=[]), solar_wind_events=src)
    frame = pd.DataFrame({'valid_time': [NOW+timedelta(hours=1)], 'v_q50': [400.]})
    result = ForecastResult('plasma_speed_quantile', frame, {})
    attach_speed_outlook(CalculationRequest('solar-wind-speed', inputs, tmp_path, {}), result)
    assert result.frame.v_q50.tolist() == [400.]
    outlook = json.loads(result.frame.cme_speed_json.iloc[0])
    assert outlook['state'] == 'unavailable' and 'Normalized' in outlook['reason']


@pytest.mark.parametrize('failed', [False, True])
def test_unchanged_donki_response_freshness_uses_last_successful_check(failed):
    snapshot = source(poll('CME', [], NOW-timedelta(days=2)))
    snapshot.latest_attempts = {'CME': {'received_at': NOW.isoformat(),
        'error': 'Timeout' if failed else None,
        'last_success_at': (NOW-timedelta(minutes=15)).isoformat()}}
    inputs = ForecastInputs(as_of=NOW, read_at=NOW, observations=Observation(points=[]),
        solar_wind_events=snapshot)
    status = forecast(inputs).source_status['CME']
    assert status['state'] == 'available'
    assert status['age_hours'] == .25
    assert 'poll_id' not in status
    assert status['sha256'] == snapshot.polls[0].sha256
