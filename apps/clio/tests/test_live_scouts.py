import asyncio
import signal
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, Mock

import pytest
import requests
from clio.ouroboros import main, scouts
from clio.ouroboros._utils import get_scouts
from common.scheduler import ready

STAMP = "2024-01-01T03:00:00Z"
AT = datetime.fromisoformat(STAMP)
SCOUTS = {scout.get_name(): scout for scout in get_scouts()}


def test_discovery_and_names():
    assert len(SCOUTS) == len(get_scouts()) == 20
    for name, scout in SCOUTS.items():
        assert type(scout).__module__.split(".")[-1] == name.replace(".", "_")
        assert (
            type(scout).__name__ == "".join(part.capitalize() for part in name.split(".")) + "Scout"
        )


def test_discovery_skips_private_modules_before_import(tmp_path, monkeypatch):
    (tmp_path / "_helper.py").write_text("raise AssertionError('private module imported')")
    monkeypatch.setattr(scouts, "__path__", [str(tmp_path)])
    assert get_scouts() == []


def fetch(monkeypatch, name, payload):
    response = Mock(text=payload)
    response.json.return_value = payload
    get = Mock(return_value=response)
    monkeypatch.setattr(requests, "get", get)
    rows = SCOUTS[name].fetch()
    get.assert_called_once()
    response.raise_for_status.assert_called_once()
    assert all(row.source == name and row.received_at >= row.observed_at for row in rows)
    return rows, get.call_args


@pytest.mark.parametrize(
    ("name", "fields", "expected"),
    [
        ("swpc.kp.1m", {"estimated_kp": "4.00"}, [("geo.kp", "4.00", "good"), ("geo.ap", "27", "good")]),
        ("swpc.kp.1m", {"estimated_kp": 0}, [("geo.kp", "0", "good"), ("geo.ap", "0", "good")]),
        ("swpc.kp.1m", {"estimated_kp": 4.67}, [("geo.kp", "4.67", "good"), ("geo.ap", "39", "good")]),
        ("swpc.kp.1m", {"estimated_kp": 9}, [("geo.kp", "9", "good"), ("geo.ap", "400", "good")]),
        ("swpc.kp.1m", {"estimated_kp": 12}, [("geo.kp", "12", "bad")]),
        (
            "swpc.kp.3h",
            {"Kp": 7, "a_running": 8, "station_count": 0},
            [("geo.kp", "7", "bad"), ("geo.ap", "8", "bad")],
        ),
        ("swpc.dst.1h", {"dst": -9999}, [("geo.dst", "-9999", "bad")]),
        ("swpc.f107", {"flux": "NaN"}, [("solar.f107", "NaN", "bad")]),
        (
            "swpc.goes.xray.background",
            {"background": "0.001"},
            [("goes.xray.background", "0.001", "good")],
        ),
        (
            "swpc.rtsw.plasma",
            {
                "source": "ace",
                "active": True,
                "proton_speed": 300,
                "proton_density": None,
                "proton_temperature": -1,
            },
            [("wind.v", "300", "good"), ("wind.n", "", "bad"), ("wind.t", "-1", "bad")],
        ),
    ],
)
def test_raw_values(monkeypatch, name, fields, expected):
    records = [dict(fields, time_tag=stamp) for stamp in (STAMP, "2099-01-01T00:00:00Z")]
    rows, _ = fetch(monkeypatch, name, records)
    assert [(row.metric, row.value, row.quality) for row in rows] == expected
    assert all(row.observed_at == AT for row in rows)


def test_mag_revisions_and_active_source(monkeypatch):
    record = {
        "time_tag": STAMP,
        "active": True,
        "bx_gsm": -1,
        "by_gsm": 2,
        "bz_gsm": -9999,
        "bt": 5,
    }
    rows, _ = fetch(
        monkeypatch,
        "swpc.rtsw.mag",
        [
            dict(record, source="ace", bx_gsm=7),
            dict(record, source="ace"),
            dict(record, source="other", overall_quality=1, bx_gsm=6),
            dict(record, source="inactive", active=False),
        ],
    )
    assert [(r.metric, r.value, r.quality) for r in rows] == [
        ("wind.bx", "-1", "good"),
        ("wind.by", "2", "good"),
        ("wind.bz", "-9999", "bad"),
        ("wind.bt", "5", "good"),
    ]


@pytest.mark.parametrize(
    ("name", "path", "energy", "metric"),
    [
        ("swpc.goes.xrs", "primary/xrays", "0.1-0.8nm", "xrs.b"),
        ("swpc.goes.protons.primary", "primary/integral-protons", ">=10 MeV", "proton.10mev"),
        ("swpc.goes.protons.secondary", "secondary/integral-protons", ">=100 MeV", "proton.100mev"),
    ],
)
def test_goes_bands(monkeypatch, name, path, energy, metric):
    rows, call = fetch(
        monkeypatch,
        name,
        [
            {"time_tag": STAMP, "energy": energy, "flux": 1},
            {"time_tag": STAMP, "energy": "other", "flux": 8},
            {"time_tag": STAMP, "energy": energy, "flux": 2},
        ],
    )
    assert call.args[0].endswith(f"/{path}-6-hour.json")
    assert [(row.metric, row.value) for row in rows] == [(metric, "2")]


def test_euvs_quality_per_line_and_shared_factor(monkeypatch):
    common = {"time_tag": STAMP, "au_factor": 1.1}
    rows, _ = fetch(
        monkeypatch,
        "swpc.goes.euvs",
        [
            dict(common, line="1216", value=7, flags={"eclipse": True}),
            dict(common, line="mgii_index", value=2),
        ],
    )
    assert [(r.metric, r.value, r.quality) for r in rows] == [
        ("goes.au.factor", "1.1", "good"),
        ("goes.lya.1216", "7", "bad"),
        ("goes.mgii.index", "2", "good"),
    ]


def test_usgs_dst3_skips_padding(monkeypatch):
    payload = {
        "times": [STAMP, "2024-01-01T03:01:00Z"],
        "values": [{"id": "Dst3", "values": [-13, None]}],
    }
    rows, call = fetch(monkeypatch, "usgs.dst.1m", payload)
    params = call.kwargs["params"]
    assert params["elements"] == "Dst3"
    assert datetime.fromisoformat(params["endtime"]) - datetime.fromisoformat(
        params["starttime"]
    ) == timedelta(hours=6)
    assert [(r.metric, r.value, r.quality) for r in rows] == [("geo.dst", "-13", "good")]


def test_solfsmy_uses_end_of_centered_window(monkeypatch):
    rows, _ = fetch(monkeypatch, "set.solfsmy", "# header\n2024 001 0 1 101 2 102 3 103 4 0\n")
    assert all(row.observed_at == datetime(2024, 2, 10, 12, tzinfo=UTC) for row in rows)
    assert [(row.metric, row.value, row.quality) for row in rows] == [
        ("solar.f107.81mean", "101", "good"),
        ("solar.s10.81mean", "102", "good"),
        ("solar.m10.81mean", "103", "good"),
        ("solar.y10.81mean", "0", "bad"),
    ]


def test_gong_selects_one_link_per_time(monkeypatch):
    rows, _ = fetch(
        monkeypatch,
        "swpc.gong.zqs",
        """
        <a href="bzqs240101t0300.fits.gz">
        <a href="https://example.org/azqs240101t0400.fits.gz">
        <a href="azqs240101t0300.fits.gz">
    """,
    )
    assert [(row.metric, row.observed_at, row.value) for row in rows] == [
        (
            "gong.zqs",
            AT,
            "https://services.swpc.noaa.gov/products/gong/zqs/azqs240101t0300.fits.gz",
        ),
    ]


@pytest.mark.parametrize(
    ("name", "payload"),
    [
        ("swpc.kp.1m", []),
        ("swpc.kp.1m", {}),
        ("swpc.kp.3h", [{"time_tag": "2024-01-01T01:00:00Z", "Kp": 3}]),
        ("swpc.rtsw.mag", [{"time_tag": STAMP, "source": "ace", "active": "true"}]),
        ("usgs.dst.1m", {"times": [STAMP], "values": [{"id": "Dst3", "values": []}]}),
    ],
)
def test_invalid_payload_is_rejected(monkeypatch, name, payload):
    with pytest.raises(ValueError):
        fetch(monkeypatch, name, payload)


def test_network_failure_propagates(monkeypatch):
    monkeypatch.setattr(requests, "get", Mock(side_effect=requests.Timeout))
    with pytest.raises(requests.Timeout):
        SCOUTS["swpc.kp.1m"].fetch()


@pytest.mark.anyio
async def test_main_skips_busy_scout_until_it_finishes(monkeypatch):
    scout = SCOUTS["sdo.aia.nrt"]
    release = asyncio.Event()

    async def poll(scout):
        await release.wait()

    run = AsyncMock(side_effect=poll)
    sleep = asyncio.sleep
    tick = 0

    stop = asyncio.Event()

    async def next_tick():
        nonlocal tick
        tick += 1
        await sleep(0)
        if tick == 2:
            assert run.await_count == 1
            release.set()
            await sleep(0)
        elif tick == 3:
            stop.set()

    monkeypatch.setattr(main, "_run_scout", run)
    monkeypatch.setattr(stop, "wait", next_tick)
    await main.main(stop, [scout])
    assert run.await_count == 2


@pytest.mark.anyio
@pytest.mark.parametrize("daily", ["celestrak.f107", "set.solfsmy"])
async def test_scouts_wait_for_their_poll_interval_after_success(monkeypatch, daily):
    clock = Mock(return_value=1000.0)
    monkeypatch.setattr(main, "time", Mock(monotonic=clock))
    monkeypatch.setattr(main, "penalties", {})
    monkeypatch.setattr(main, "_save_observations", AsyncMock())
    fetches = {}
    for name in (daily, "swpc.kp.1m"):
        fetches[name] = Mock(return_value=[])
        monkeypatch.setattr(type(SCOUTS[name]), "fetch", fetches[name])

    async def poll(at):
        clock.return_value = at
        for name in fetches:
            await main._run_scout(SCOUTS[name])
        return [fetch.call_count for fetch in fetches.values()]

    hours = 60 * 60
    assert await poll(1000) == [1, 1]
    assert await poll(1060) == [1, 2]
    assert await poll(1000 + 6 * hours - 1) == [1, 3]
    assert await poll(1000 + 6 * hours) == [2, 4]

    # A failure still retries after two minutes, not after the full interval.
    fetches[daily].side_effect = requests.Timeout
    assert await poll(1000 + 12 * hours) == [3, 5]
    assert await poll(1000 + 12 * hours + 119) == [3, 6]
    assert await poll(1000 + 12 * hours + 120) == [4, 7]


@pytest.mark.anyio
@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
async def test_serve_reports_heartbeat_and_finishes_scout_on_shutdown(monkeypatch, tmp_path, sig):
    heartbeat = tmp_path / "ouroboros-state.json"
    started = asyncio.Event()
    release = asyncio.Event()
    finished = Mock()
    handlers = {}

    async def run(scout):
        started.set()
        await release.wait()
        finished()

    monkeypatch.setattr(main, "_get_scouts", lambda: [SCOUTS["sdo.aia.nrt"]])
    monkeypatch.setattr(main, "_run_scout", run)
    monkeypatch.setattr(
        asyncio.get_running_loop(), "add_signal_handler", lambda sig, callback: handlers.update({sig: callback})
    )

    assert not ready(heartbeat)
    task = asyncio.create_task(main.serve(heartbeat))
    await asyncio.wait_for(started.wait(), timeout=2)
    assert ready(heartbeat)
    handlers[sig]()
    release.set()
    await asyncio.wait_for(task, timeout=2)
    finished.assert_called_once()


@pytest.mark.anyio
async def test_serve_writes_no_heartbeat_when_scouts_fail_to_load(monkeypatch, tmp_path):
    heartbeat = tmp_path / "ouroboros-state.json"
    monkeypatch.setattr(main, "_get_scouts", Mock(side_effect=ImportError("broken scout")))
    monkeypatch.setattr(asyncio.get_running_loop(), "add_signal_handler", Mock())

    with pytest.raises(ImportError, match="broken scout"):
        await main.serve(heartbeat)
    assert not heartbeat.exists()


@pytest.mark.anyio
async def test_scout_only_saves_raw_observations_and_preserves_receipt(file_database, monkeypatch):
    from clio.db.models.observation import Observation
    from clio.db.models.raw_observation import RawObservation
    from clio.ouroboros._storage import save_observations
    from sqlalchemy import select

    now = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    payload = [{"time_tag": now.isoformat(), "energy": ">=10 MeV", "flux": "4", "satellite": 19}]
    rows, _ = fetch(monkeypatch, "swpc.goes.protons.primary", payload)
    receipt = rows[0].received_at
    await save_observations(rows)
    rows[0].received_at += timedelta(minutes=1)
    await save_observations(rows)
    with file_database.connect() as conn:
        assert conn.execute(select(RawObservation.value, RawObservation.spacecraft)).one() == ("4", "GOES-19")
        assert conn.scalar(select(RawObservation.received_at)) == receipt
        assert conn.scalar(select(Observation.id)) is None


@pytest.mark.anyio
@pytest.mark.parametrize("primary_first", [False, True])
async def test_scouts_keep_both_sources(file_database, primary_first):
    from clio.db.models.raw_observation import RawObservation
    from clio.ouroboros._storage import save_observations
    from clio.ouroboros.scouts._numeric import Samples
    from sqlalchemy import select

    now = datetime.now(UTC).replace(second=0, microsecond=0)
    primary = Samples("usgs.dst.1m")
    primary.add(now, "geo.dst", -30, accepts=lambda dst: True)
    fallback = Samples("swpc.dst.1h")
    fallback.add(now, "geo.dst", -25, accepts=lambda dst: True)
    for feed in ([primary, fallback] if primary_first else [fallback, primary]):
        await save_observations(feed.observations())
    with file_database.connect() as conn:
        assert set(conn.execute(select(RawObservation.source, RawObservation.value))) == {
            ("usgs.dst.1m", "-30"), ("swpc.dst.1h", "-25"),
        }


@pytest.mark.anyio
async def test_correction_before_latest_observation(file_database):
    from clio.db.models.raw_observation import RawObservation
    from clio.ouroboros._storage import save_observations
    from clio.ouroboros.scouts._numeric import Samples
    from sqlalchemy import select

    now = datetime.now(UTC).replace(second=0, microsecond=0)
    previous = now - timedelta(minutes=1)
    for value in (310, 340):
        feed = Samples("swpc.rtsw.plasma")
        feed.add(previous, "wind.v", value)
        feed.add(now, "wind.v", 350)
        await save_observations(feed.observations())
    with file_database.connect() as conn:
        assert conn.scalars(select(RawObservation.value).order_by(RawObservation.observed_at)).all() == ["340", "350"]
