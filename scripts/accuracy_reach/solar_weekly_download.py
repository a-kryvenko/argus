"""Archive weekly NOAA 27-day outlooks used when the RSGA horizon has expired."""

from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
import json
from solar_download import STORE, END, acquire

URL = "https://www.ngdc.noaa.gov/stp/space-weather/swpc-products/weekly_reports/PRFs_of_SGD"
FIRST = date(2023, 12, 4)
FIRST_NUMBER = 2518


def run() -> None:
    directory = STORE / "weekly"
    directory.mkdir(exist_ok=True)

    def weekly(n: int) -> dict:
        issue = FIRST + timedelta(weeks=n)
        filename = f"prf{FIRST_NUMBER + n}.pdf"
        return dict(
            issue_date=issue.isoformat(),
            **acquire(f"{URL}/{issue:%Y/%m}/{filename}", directory / filename, b"%PDF"),
        )

    with ThreadPoolExecutor(max_workers=6) as pool:
        records = list(pool.map(weekly, range((END - FIRST).days // 7 + 1)))
    (directory / "sources.json").write_text(json.dumps(records, indent=2) + "\n")
    print(sum("sha256" in row for row in records), len(records))


if __name__ == "__main__":
    run()
