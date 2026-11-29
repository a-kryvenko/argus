"""Validate Prophet releases and manage Intelligence processing."""
import argparse
import asyncio
from datetime import UTC, datetime
import json
import os
from pathlib import Path
from uuid import UUID

import httpx
from common.schemas.forecast_release import ForecastRelease, PRODUCT_ARTIFACTS

# Solar radiation has a reserved contract but no published product yet.
PROCESS_PRODUCTS = tuple(product for product in PRODUCT_ARTIFACTS if product != 'solar-radiation')

MAX_RESPONSE_BYTES = 64 * 1024 * 1024


def fetch_release(product, *, release_id=None, known_release_id: UUID | None = None, transport=None) -> ForecastRelease | None:
    if product not in PRODUCT_ARTIFACTS:
        raise ValueError('Unsupported product')
    url, token = os.getenv('FORECASTS_URL'), os.getenv('FORECASTS_SERVICE_TOKEN')
    if not url or not token:
        raise ValueError('FORECASTS_URL and FORECASTS_SERVICE_TOKEN are required')
    suffix = 'latest' if release_id is None else f'releases/{UUID(str(release_id))}'
    headers = {'Authorization': f'Bearer {token}'}
    if known_release_id is not None:
        headers['If-None-Match'] = f'"{known_release_id}"'
    with httpx.Client(timeout=httpx.Timeout(60, connect=10), follow_redirects=False,
                      trust_env=False, transport=transport) as client:
        with client.stream('GET', url.rstrip('/') + f'/internal/v1/forecasts/{product}/{suffix}',
                           headers=headers) as response:
            if known_release_id is not None and response.status_code == 304:
                if response.headers.get('ETag') != headers['If-None-Match']:
                    raise ValueError('Unexpected release validator')
                return None
            response.raise_for_status()
            content = bytearray()
            for chunk in response.iter_bytes():
                content.extend(chunk)
                if len(content) > MAX_RESPONSE_BYTES:
                    raise ValueError('Response too large')
    release = ForecastRelease.model_validate_json(content)
    if release.product != product or (release_id is not None and str(release.release_id) != str(release_id)):
        raise ValueError('Unexpected release')
    return release


def check(product, *, release_id=None, transport=None):
    release = fetch_release(product, release_id=release_id, transport=transport)
    return {'contract_version': 1, 'service': 'intelligence', 'status': 'ok', 'mode': 'stub',
            'checked_at': datetime.now(UTC).isoformat(), 'product': product,
            'release_id': str(release.release_id), 'run_id': str(release.run_id),
            'issue_time': release.issue_time.isoformat(), 'artifact_count': len(release.artifacts),
            'risk_assessment': None,
            'note': 'HTTP integration and release contract validated; model readiness and satellite risks are not assessed.'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    checker = commands.add_parser('check')
    checker.add_argument('product', choices=PRODUCT_ARTIFACTS, nargs='?', default='solar-wind-speed')
    checker.add_argument('--release-id', type=UUID)
    for command in ('worker', 'process', 'status'):
        sub = commands.add_parser(command, aliases=['refresh'] if command == 'process' else [])
        sub.add_argument('product', choices=PRODUCT_ARTIFACTS if command == 'worker' else ('all', *PROCESS_PRODUCTS),
                         nargs='?', default='solar-wind-speed' if command == 'worker' else 'all')
        if command == 'worker':
            sub.add_argument('--heartbeat-file', type=Path)
    commands.add_parser('serve')
    args = parser.parse_args(argv)
    if args.command == 'serve':
        import uvicorn
        uvicorn.run('intelligence.main:app', host='0.0.0.0', port=8000)
        return
    if args.command in ('worker', 'process', 'refresh', 'status'):
        from intelligence import worker
        try:
            if args.command == 'worker':
                worker.worker(args.product, heartbeat_file=args.heartbeat_file)
                return
            operation = worker.status if args.command == 'status' else worker.process_once
            async def execute():
                from common.db.session import dispose_engine
                try:
                    return ([await operation(product) for product in PROCESS_PRODUCTS]
                            if args.product == 'all' else await operation(args.product))
                finally:
                    await dispose_engine()
            result = asyncio.run(execute())
        except Exception:
            print(json.dumps({'service': 'intelligence', 'status': 'error', 'error': 'Database or release processing unavailable'}))
            raise SystemExit(1) from None
        print(json.dumps(result, default=str))
        return
    try:
        result = check(args.product, release_id=args.release_id)
    except (httpx.HTTPError, ValueError):
        # Never log response bodies, credentials or validation input payloads.
        print(json.dumps({'service': 'intelligence', 'status': 'error', 'mode': 'stub',
                          'product': args.product, 'error': 'Forecast configuration, HTTP request or release validation failed.'}))
        raise SystemExit(1) from None
    print(json.dumps(result))
