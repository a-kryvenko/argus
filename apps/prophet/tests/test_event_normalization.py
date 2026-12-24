import hashlib
import json
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from forecast.event_inputs import EventInputs, SourcePoll
from prophet.services.events.donki import normalize_event_inputs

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
    return EventInputs(read_at=NOW, polls=list(polls))


def test_external_predictions_are_inputs_without_forecast_status_or_quantiles():
    observations, predictions = normalize_event_inputs(source(poll('WSAEnlilSimulations', [simulation()])))
    assert observations == [] and len(predictions) == 1
    prediction = predictions[0]
    assert prediction.cme_ids == ['cme1'] and prediction.glancing_blow
    assert prediction.earth_arrival_at == datetime(2026, 10, 14, 12, tzinfo=UTC)
    assert not {'status', 'probability', 'arrival_q10'}.intersection(prediction.model_dump())
    assert len(prediction.receipts) == 1 and prediction.receipts[0].sha256


def test_alternatives_and_retractions_are_retained_for_prophet_selection():
    rows = [simulation(), simulation(arrival=None, completed='2026-10-13T11:00Z', link='run2')]
    observations, predictions = normalize_event_inputs(source(poll('WSAEnlilSimulations', rows)))
    assert observations == [] and len(predictions) == 2
    assert predictions[1].simulation_id == 'run2' and predictions[1].earth_arrival_at is None
    _, combined = normalize_event_inputs(source(poll('WSAEnlilSimulations', [simulation(('cme1', 'cme2'))])))
    assert combined[0].cme_ids == ['cme1', 'cme2']


def test_nested_simulations_restore_missing_standalone_ids_without_order_dependency():
    nested = simulation()
    nested.pop('cmeInputs')
    nested['cmeIDs'] = ['cme1']
    cme = {'activityID': 'cme1', 'startTime': '2026-10-12T00:00Z',
               'cmeAnalyses': [{'enlilList': [nested]}]}
    observations, predictions = normalize_event_inputs(source(poll('WSAEnlilSimulations', [simulation(ids=())]), poll('CME', [cme])))
    assert len(observations) == 1 and observations[0].status == 'detected'
    assert predictions[0].cme_ids == ['cme1'] and len(predictions[0].receipts) == 2
    _, unknown = normalize_event_inputs(source(poll('WSAEnlilSimulations', [simulation(ids=())])))
    assert unknown[0].cme_ids == []


@pytest.mark.parametrize('change', ['completion', 'submission', 'invalid_arrival'])
def test_future_or_invalid_information_is_not_used(change):
    row = simulation()
    received = NOW
    if change == 'completion':
        row['modelCompletionTime'] = '2026-10-13T13:00Z'
    if change == 'submission':
        row['submissionTime'] = '2026-10-13T13:00Z'
    if change == 'invalid_arrival':
        row['estimatedShockArrivalTime'] = 'invalid'
    observations, predictions = normalize_event_inputs(source(poll('WSAEnlilSimulations', [row], received)))
    assert observations == []
    if change == 'invalid_arrival':
        assert len(predictions) == 1 and predictions[0].invalid_reason == 'invalid_arrival_time'
    else:
        assert predictions == []


def test_hss_and_ips_are_observations_only_and_other_targets_are_excluded():
    hss = {'hssID': 'hss1', 'eventTime': '2026-10-13T01:00Z', 'instruments': [{'displayName': 'ACE: SWEPAM'}]}
    ips = {'activityID': 'ips1', 'eventTime': '2026-10-13T01:00Z', 'location': 'STEREO A'}
    result, predictions = normalize_event_inputs(source(poll('HSS', [hss]), poll('IPS', [ips])))
    assert predictions == []
    assert len(result) == 1 and result[0].kind == 'hss' and result[0].status == 'observed'
    assert result[0].arrival_at is None
    hss['eventTime'] = '2026-10-14T01:00Z'
    assert normalize_event_inputs(source(poll('HSS', [hss]))) == ([], [])


def test_initial_speed_uses_causal_analysis_and_merged_receipt_time():
    received = NOW-timedelta(minutes=5)
    cme = {'activityID': 'cme1', 'startTime': '2026-10-12T00:00Z', 'cmeAnalyses': [
        {'speed': 800, 'isMostAccurate': False}, {'speed': 900, 'isMostAccurate': True},
        {'speed': 1900, 'isMostAccurate': True, 'submissionTime': '2026-10-14T00:00Z'}]}
    observations, predictions = normalize_event_inputs(source(poll('CME', [cme]), poll('WSAEnlilSimulations', [simulation()], received)))
    assert observations[0].initial_speed_km_s == 900 and observations[0].available_at == NOW
    assert predictions[0].simulation_id == 'run1' and predictions[0].available_at == received


def test_latest_full_poll_wins_independently_of_input_order():
    old = poll('WSAEnlilSimulations', [simulation()], NOW-timedelta(minutes=1))
    replacement = poll('WSAEnlilSimulations', [], NOW)
    assert normalize_event_inputs(source(replacement, old)) == ([], [])


def test_normalization_does_not_apply_forecast_horizon():
    _, predictions = normalize_event_inputs(source(poll('WSAEnlilSimulations', [simulation(arrival='2026-11-01T00:00Z')])))
    assert len(predictions) == 1


def test_snapshot_is_rechecked_only_after_a_successful_poll():
    row = {'activityID': 'cme1', 'startTime': '2026-10-13T12:04Z'}
    snapshot = poll('CME', [row], NOW - timedelta(minutes=5))
    assert normalize_event_inputs(source(snapshot)) == ([], [])
    snapshot.received_at = NOW
    events, _ = normalize_event_inputs(source(snapshot))
    assert [event.event_id for event in events] == ['cme1']


@pytest.mark.parametrize("version", [3, 4, 5])
def test_read_donki_originals_and_forecast(monkeypatch, version):
    import httpx
    from forecast.inputs import ForecastInputs
    from forecast.observation import Observation
    from prophet.services.events.arrival import forecast_events
    from prophet.services.inputs import donki

    nested = simulation(ids=())
    cme = {'activityID': 'cme1', 'startTime': '2026-10-12T00:00Z',
           'cmeAnalyses': [{'speed': 900, 'enlilList': [nested]}]}
    polls = [poll('CME', [cme]), poll('WSAEnlilSimulations', [simulation(ids=())]), poll('HSS', [])]
    objects = {item.endpoint: json.dumps(item.records).encode() for item in polls}
    payload = {'schema_version': version, 'read_at': NOW.isoformat(), 'polls': [
        dict(item.model_dump(mode='json'), record_count=len(item.records),
             file={'id': str(uuid4()), 'timestamp': NOW.isoformat(), 'bucket': 'private', 'key': item.endpoint})
        for item in polls
    ]}
    for item in payload['polls']:
        if version < 5:
            item['poll_id'] = str(uuid4())
        if version >= 4:
            del item['record_count']
    reads = []

    def download(file, *, max_bytes):
        reads.append(file.key)
        if len(reads) == 1:
            raise FileNotFoundError(file.key)
        return objects[file.key]

    monkeypatch.setattr(donki, 'read_reference', download)
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))) as client:
        inputs = donki.read_events(client, 'http://clio', 'token')
        assert inputs.events[0].initial_speed_km_s == 900
        prediction, = inputs.enlil_arrivals
        assert prediction.cme_ids == ['cme1']
        assert [(r.endpoint, r.sha256, r.received_at) for r in prediction.receipts] == [
            (item.endpoint, item.sha256, NOW) for item in polls[:2]
        ]
        assert all(not item.records for item in inputs.polls)
        report = forecast_events(ForecastInputs(as_of=NOW, read_at=NOW, observations=Observation(points=[]),
                                                solar_wind_events=inputs))
        assert 'poll_id' not in report.model_dump_json()
        assert report.events[0].arrival_receipts == prediction.receipts
        assert report.source_status['CME']['record_count'] == 1
        assert report.source_status['HSS']['record_count'] == 0
        assert report.source_status['HSS']['state'] == 'available'
        assert report.source_status['IPS']['state'] == 'unavailable'
        assert report.events[0].arrival_at == datetime(2026, 10, 14, 12, tzinfo=UTC)
        objects['CME'] = b'[]'
        with pytest.raises(ValueError, match='checksum'):
            donki.read_events(client, 'http://clio', 'token')


def test_retraction_overrides_nested_prediction_until_standalone_feed_is_empty():
    cme = poll('CME', [{'activityID': 'cme1', 'startTime': '2026-10-12T00:00Z',
                       'cmeAnalyses': [{'enlilList': [simulation()]}]}])
    standalone = poll('WSAEnlilSimulations', [simulation(arrival=None, ids=())], NOW - timedelta(minutes=1))
    _, predictions = normalize_event_inputs(source(cme, standalone))
    assert predictions[0].earth_arrival_at is None
    assert predictions[0].cme_ids == ['cme1']
    _, predictions = normalize_event_inputs(source(cme, standalone, poll('WSAEnlilSimulations', [])))
    assert predictions[0].earth_arrival_at == datetime(2026, 10, 14, 12, tzinfo=UTC)
    assert [r.endpoint for r in predictions[0].receipts] == ['CME']
