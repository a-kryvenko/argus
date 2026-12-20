"""Serve assessments, monitor spacecraft and check forecast inputs."""
import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

import httpx
from intelligence_core.api import PRODUCTS

from intelligence.forecast_inputs import fetch_release


def check(product, *, release_id=None, transport=None):
    release = fetch_release(product, release_id=release_id, transport=transport)
    return {'contract_version': 1, 'service': 'intelligence', 'status': 'ok',
            'checked_at': datetime.now(UTC).isoformat(), 'product': product,
            'release_id': str(release.release_id), 'run_id': str(release.run_id),
            'issue_time': release.issue_time.isoformat(), 'artifact_count': len(release.artifacts),
            'risk_assessment': None,
            'note': 'Input integrity checked. No risk assessment performed.'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    checker = commands.add_parser('check')
    checker.add_argument('product', choices=PRODUCTS, nargs='?', default='atmospheric-density')
    checker.add_argument('--release-id', type=UUID)
    commands.add_parser('worker').add_argument('--heartbeat-file', type=Path)
    commands.add_parser('serve')
    args = parser.parse_args(argv)
    if args.command == 'serve':
        import uvicorn
        uvicorn.run('intelligence.main:app', host='0.0.0.0', port=8000)
        return
    if args.command == 'worker':
        from intelligence.worker import worker
        worker(heartbeat_file=args.heartbeat_file)
        return
    try:
        result = check(args.product, release_id=args.release_id)
    except (httpx.HTTPError, ValueError):
        # Never log response bodies, credentials or validation input payloads.
        print(json.dumps({'service': 'intelligence', 'status': 'error',
                          'product': args.product, 'error': 'Forecast configuration, HTTP request or release validation failed.'}))
        raise SystemExit(1) from None
    print(json.dumps(result))
