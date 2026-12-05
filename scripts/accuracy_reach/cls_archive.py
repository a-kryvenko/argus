"""Collect and normalize archived absolute F10.7 forecasts from the public CLS FTP."""

import argparse
import calendar
import csv
import ftplib
import hashlib
import io
import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT / "data/mnt/accuracy_reach/cls"
HOST = "ftpsedr.cls.fr"
REMOTE = "/pub/previsol/solarflux/forecast/absolute"
# A daily CLS issue contains about 30 forecast dates. Include prior issues still
# eligible when the first 2024 cutoffs are reached, even if a later file is absent.
FIRST = date(2023, 12, 1)
LAST = date(2026, 12, 4)
UTC = timezone.utc
FORECAST_COLUMNS = (
    "source_file",
    "nominal_date",
    "created_utc",
    "ftp_modified_utc",
    "available_utc",
    "target_date",
    "f107",
    "f107_flag",
)
MANIFEST_COLUMNS = (
    "nominal_date",
    "source_file",
    "url",
    "status",
    "created_utc",
    "ftp_modified_utc",
    "available_utc",
    "file_bytes",
    "sha256",
    "flagged_forecast_rows",
    "eligible_rows",
)


def atomic_write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(content)
    Path(tmp.name).replace(path)


def write_csv(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(path, stream.getvalue().encode())


def months() -> list[date]:
    days = (FIRST + timedelta(days=n) for n in range((LAST - FIRST).days + 1))
    return [day for day in days if day.day == 1]


def days_in_month(month: date) -> list[date]:
    last_day = min(
        month.replace(day=calendar.monthrange(month.year, month.month)[1]), LAST
    )
    return [month + timedelta(days=n) for n in range((last_day - month).days + 1)]


def filename(day: date) -> str:
    return f"radio_flux_absolute_forecast_{day:%Y%m%d}.txt"


def listing_path(month: date) -> Path:
    return STORE / "listings" / f"{month:%Y-%m}.json"


def raw_path(day: date) -> Path:
    return STORE / "raw" / f"{day:%Y/%m}" / filename(day)


def iso(value: datetime) -> str:
    return value.isoformat().replace("+00:00", "Z")


def collect_month(month: date) -> None:
    listing = listing_path(month)
    for attempt in range(4):
        try:
            with ftplib.FTP(HOST, timeout=30) as ftp:
                ftp.login()
                directory = f"{REMOTE}/{month:%Y/%m}"
                try:
                    ftp.cwd(directory)
                except ftplib.error_perm as exc:
                    if "No such file or directory" not in str(exc):
                        raise
                    # The newest months stay in the flat directory until CLS archives them.
                    directory = REMOTE
                    ftp.cwd(directory)
                wanted = {filename(day): day for day in days_in_month(month)}
                entries = {
                    name: {
                        "size": int(facts["size"]),
                        "modify": facts["modify"],
                        "url": f"ftp://{HOST}{directory}/{name}",
                    }
                    for name, facts in ftp.mlsd(facts=["type", "size", "modify"])
                    if facts["type"] == "file" and name in wanted
                }
                cached = json.loads(listing.read_bytes()) if listing.exists() else {}
                for name, facts in sorted(entries.items()):
                    path = raw_path(wanted[name])
                    previous = cached.get(name, {})
                    if (
                        previous.get("modify") == facts["modify"]
                        and path.is_file()
                        and path.stat().st_size == facts["size"]
                        and hashlib.sha256(path.read_bytes()).hexdigest()
                        == previous.get("sha256")
                    ):
                        facts["sha256"] = previous["sha256"]
                        continue
                    payload = io.BytesIO()
                    ftp.retrbinary("RETR " + name, payload.write)
                    content = payload.getvalue()
                    if len(content) != facts["size"] or not content.startswith(
                        b"# File created by CLS"
                    ):
                        raise ValueError(
                            f"{name}: response does not match the listed CLS file"
                        )
                    facts["sha256"] = hashlib.sha256(content).hexdigest()
                    atomic_write(path, content)
                atomic_write(listing, (json.dumps(entries, indent=2) + "\n").encode())
                return
        except ftplib.all_errors:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def read_issue(raw: bytes) -> tuple[datetime, list[dict]]:
    text = raw.decode("ascii")
    header, data = [], []
    for line in text.splitlines():
        if line.startswith("#"):
            header.append(line)
        elif line.strip():
            data.append(line)
    match = re.fullmatch(r"# File created by CLS on\s+(.+?)\s*", header[0])
    if not match or not any("not adjusted to 1 AU" in line for line in header):
        raise ValueError("Expected an absolute-flux CLS product and UTC issue header")
    created = datetime.strptime(match[1], "%a %b %d %H:%M:%S UTC %Y").replace(
        tzinfo=UTC
    )
    columns = next(
        line.lstrip("# ").split()
        for line in header
        if line.lstrip("# ").startswith("year month")
    )
    forecast_rows = []
    previous_day = None
    for line in data:
        row = dict(zip(columns, line.split(), strict=True))
        target = date(int(row["year"]), int(row["month"]), int(row["day"]))
        if target != date(1950, 1, 1) + timedelta(days=int(row["cont_day"])):
            raise ValueError(f"CLS civil date and day count disagree at {target}")
        if previous_day is not None and target <= previous_day:
            raise ValueError(f"Non-increasing CLS target date: {target}")
        previous_day = target
        flag = int(row["f10.7_f"])
        if flag < 0 or not flag & 8:
            continue
        flux = float(row["f10.7_c"])
        if flux == -1:
            continue
        if not math.isfinite(flux) or flux <= 0:
            raise ValueError(f"Invalid forecast flux {flux} at {target}")
        forecast_rows.append(
            dict(target_date=target.isoformat(), f107=flux, f107_flag=flag)
        )
    return created, forecast_rows


def normalize() -> None:
    forecasts, inventory = [], []
    for month in months():
        entries = json.loads(listing_path(month).read_bytes())
        for day in days_in_month(month):
            path = raw_path(day)
            source = {
                "nominal_date": day.isoformat(),
                "source_file": path.relative_to(STORE).as_posix(),
            }
            facts = entries.get(filename(day))
            if facts is None:
                inventory.append(
                    dict(**source, status="absent_from_ftp_listing", eligible_rows=0)
                )
                continue
            raw = path.read_bytes()
            if (
                len(raw) != facts["size"]
                or hashlib.sha256(raw).hexdigest() != facts["sha256"]
            ):
                raise ValueError(f"{path}: changed since FTP collection")
            try:
                created, daily = read_issue(raw)
            except (ValueError, StopIteration, KeyError) as exc:
                raise ValueError(f"Cannot parse {path}") from exc
            modified = datetime.strptime(facts["modify"], "%Y%m%d%H%M%S").replace(
                tzinfo=UTC
            )
            # MLSD records the last modification on the public server. It is a proxy
            # for availability when the original delivery time is unknown.
            available = max(created, modified)
            source.update(
                created_utc=iso(created),
                ftp_modified_utc=iso(modified),
                available_utc=iso(available),
            )
            # A different creation date marks a possible archive reconstruction.
            # Keep its receipt so the excluded issue remains auditable.
            eligible = created.date() == day
            if eligible:
                forecasts.extend(dict(**source, **row) for row in daily)
            inventory.append(
                dict(
                    **source,
                    status="issued" if eligible else "creation_date_mismatch",
                    url=facts["url"],
                    file_bytes=facts["size"],
                    sha256=facts["sha256"],
                    flagged_forecast_rows=len(daily),
                    eligible_rows=len(daily) if eligible else 0,
                )
            )
    write_csv(STORE / "inventory.csv", MANIFEST_COLUMNS, inventory)
    write_csv(STORE / "forecasts.csv", FORECAST_COLUMNS, forecasts)
    print(
        f"CLS archive: {len(inventory)} nominal dates, {len(forecasts)} forecast records"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline", action="store_true", help="Verify and parse the collected snapshot"
    )
    args = parser.parse_args()
    if not args.offline:
        with ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(collect_month, months()))
    normalize()


if __name__ == "__main__":
    main()
