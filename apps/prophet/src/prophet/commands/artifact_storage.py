"""One-time forecast payload migration."""
import json
import logging
from argparse import Namespace
from dataclasses import asdict

from prophet.config import load_config
from prophet.services.releases.storage_migration import (
    migrate_storage,
    pending_artifact_storage,
)

logger = logging.getLogger(__name__)


async def run(args: Namespace) -> int:
    if args.dry_run:
        remaining, remaining_bytes, _ = await pending_artifact_storage()
        print(json.dumps({'dry_run': True, 'remaining': remaining, 'remaining_bytes': remaining_bytes}))
        return 0
    if load_config().artifact_storage != 's3':
        logger.error('Forecast artifact writes must use s3 before migrating historical payloads')
        return 1
    result = await migrate_storage(batch_size=args.batch)
    print(json.dumps(asdict(result)))
    return int(result.failed > 0 or result.remaining > result.deferred)
