from datetime import datetime

from clio.db.models.raw_observation import RawObservation
from clio.ouroboros.scouts._numeric import Samples, json_records, utc_time


def active_wind(url: str) -> dict[datetime, dict]:
    # Apply revisions per spacecraft before choosing the active instrument.
    latest = {}
    for row in json_records(url):
        if not isinstance(row["active"], bool) or not row["source"]:
            raise ValueError("Invalid RTSW source selection")
        latest[utc_time(row["time_tag"]), row["source"]] = row

    selected = {}
    for (at, _), row in latest.items():
        if row["active"] and (at not in selected or selected[at].get("overall_quality")):
            selected[at] = row
    return selected


def proton_flux(url: str, source: str) -> list[RawObservation]:
    bands = {">=10 MeV": "proton.10mev", ">=100 MeV": "proton.100mev"}
    return goes_flux(url, source, bands, minutes=5)


def goes_flux(url: str, source: str, bands: dict[str, str], minutes: int) -> list[RawObservation]:
    records = json_records(url)
    samples = Samples(source)
    for row in records:
        metric = bands.get(row["energy"])
        if metric is None:
            continue
        at = utc_time(row["time_tag"])
        if at.minute % minutes or at.second or at.microsecond:
            continue
        satellite = row.get("satellite")
        spacecraft = f"GOES-{satellite}" if type(satellite) is int else None
        samples.add(at, metric, row["flux"], spacecraft=spacecraft)
    return samples.observations()
