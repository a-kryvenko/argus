"""Prophet command parsing and execution; handlers only perform their operation."""
import argparse
import asyncio
import logging

from prophet.services.generation.products import GENERATION_CHOICES, VERIFIED_PRODUCTS


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)

    generation = commands.add_parser('generation')
    generation.add_argument('product', nargs='?', choices=GENERATION_CHOICES, default='all')

    verification = commands.add_parser('verification')
    verification.add_argument('product', nargs='?', choices=(*VERIFIED_PRODUCTS, 'all'), default='solar-wind-speed')

    commands.add_parser('summary')
    commands.add_parser('verification-summary')
    commands.add_parser('backfill-artifact-issue-time')

    artifacts = commands.add_parser('artifacts')
    migrations = artifacts.add_subparsers(dest='artifact_command', required=True)
    migrate_storage = migrations.add_parser('migrate-storage')
    migrate_storage.add_argument('--batch', type=_positive_int, default=100, help='artifact keys per batch')
    migrate_storage.add_argument('--dry-run', action='store_true', help='count PostgreSQL payloads without changing storage')

    cleanup = commands.add_parser('cleanup')
    cleanup.add_argument('--apply', action='store_true')

    args = parser.parse_args(argv)

    from common.runtime import run_command

    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    result = run_command(lambda: invoke(args.command, args))
    if result:
        raise SystemExit(result)


def invoke(name, args):
    if name == 'generation':
        from prophet.commands.generation import run
    elif name == 'verification':
        from prophet.commands.verification import run
    elif name == 'verification-summary':
        from prophet.commands.verification_summary import run
    elif name == 'summary':
        from prophet.commands.summary import run
    elif name == 'cleanup':
        from prophet.commands.cleanup import run
    elif name == 'backfill-artifact-issue-time':
        from prophet.commands.backfill_artifact_issue_time import run
    elif name == 'artifacts':
        from prophet.commands.artifact_storage import run
    else:
        raise ValueError(f'Unknown Prophet command: {name}')

    from common.db.session import dispose_engine

    async def execute():
        try:
            return await run(args)
        finally:
            await dispose_engine()

    return asyncio.run(execute())


if __name__ == '__main__':
    main()
