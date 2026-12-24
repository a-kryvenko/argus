import re
from datetime import UTC, datetime
from urllib.parse import urljoin, urlparse

import requests

from clio.db.models.raw_observation import RawObservation
from clio.ouroboros.scouts import Scout


class SwpcGongZqsScout(Scout):
    NAME = "swpc.gong.zqs"
    SERVICE = "NOAA SWPC"
    DESCRIPTION = "NSO GONG zero-point-corrected synoptic magnetograms"
    URL = "https://services.swpc.noaa.gov/products/gong/zqs/"

    @classmethod
    def fetch(cls) -> list[RawObservation]:
        response = requests.get(cls.URL, timeout=25)
        response.raise_for_status()
        received_at = datetime.now(UTC)
        links = {}
        for href in re.findall(
            r"""href=["']([^"']+\.fits\.gz)["']""", response.text, re.IGNORECASE
        ):
            url = urljoin(cls.URL, href)
            if not url.startswith(cls.URL):
                continue
            match = re.search(
                r"[a-z]+(\d{6}t\d{4})[^/]*\.fits\.gz$", urlparse(url).path, re.IGNORECASE
            )
            if not match:
                continue
            at = datetime.strptime("20" + match[1], "%Y%m%dt%H%M").replace(tzinfo=UTC)
            if at <= received_at:
                # Several stations can publish the same observation time.
                links[at] = min(url, links.get(at, url))

        return [
            RawObservation(
                received_at=received_at,
                observed_at=at,
                metric="gong.zqs",
                value=url,
                source=cls.get_name(),
                quality="good",
            )
            for at, url in sorted(links.items())
        ]
