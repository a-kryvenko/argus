import logging
from argparse import Namespace

from prophet.services.releases.publication import backfill_issue_times

logger = logging.getLogger(__name__)


async def run(_args: Namespace) -> int:
    updated, failed, deferred = await backfill_issue_times()
    logger.info('Artifact issue times backfilled: %d; failed: %d; deferred: %d', updated, failed, deferred)
    return int(failed > 0)
