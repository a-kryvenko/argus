import subprocess
import sys

import pytest


def test_cli_help_is_available_without_loading_models():
    result = subprocess.run(
        [sys.executable, '-c', 'from prophet.cli import main; main()', '--help'],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert '{generation,verification,summary,verification-summary,backfill-artifact-issue-time,artifacts,cleanup}' in result.stdout


def test_artifact_migration_cli_passes_options(monkeypatch):
    from unittest.mock import Mock

    from common import runtime
    from prophet import cli

    invoke = Mock()
    monkeypatch.setattr(cli, 'invoke', invoke)
    monkeypatch.setattr(runtime, 'run_command', lambda run: run())
    invoke.return_value = 0
    cli.main(['artifacts', 'migrate-storage', '--batch', '12', '--dry-run'])
    command, args = invoke.call_args.args
    assert command == 'artifacts'
    assert args.artifact_command == 'migrate-storage'
    assert args.batch == 12 and args.dry_run


@pytest.mark.parametrize('product', ['solar-wind-speed', 'hmf'])
def test_generation_generates_selected_product(monkeypatch, product):
    from contextlib import nullcontext
    from unittest.mock import AsyncMock

    from common import runtime
    from prophet import cli
    from prophet.db import locks as worker
    from prophet.services.generation import cycle
    generate = AsyncMock()
    monkeypatch.setattr(cycle, 'generate', generate)
    monkeypatch.setattr(worker, 'generation_lock', nullcontext)
    monkeypatch.setattr(runtime, 'run_command', lambda run: run())
    cli.main(['generation', product])
    generate.assert_called_once_with(product, writer=None)


@pytest.mark.parametrize('failure', [None, RuntimeError('failed'), SystemExit(130)])
def test_invoke_disposes_database_after_command(monkeypatch, failure):
    from argparse import Namespace
    from unittest.mock import AsyncMock

    from common.db import session
    from prophet import cli
    from prophet.commands import cleanup

    run = AsyncMock(return_value=None, side_effect=failure)
    dispose = AsyncMock()
    monkeypatch.setattr(cleanup, 'run', run)
    monkeypatch.setattr(session, 'dispose_engine', dispose)
    args = Namespace(days=90, apply=False)
    if failure is None:
        cli.invoke('cleanup', args)
    else:
        with pytest.raises(type(failure)):
            cli.invoke('cleanup', args)
    run.assert_awaited_once_with(args)
    dispose.assert_awaited_once()


@pytest.mark.parametrize('arguments', [
    ['unknown-command'], ['serve'], ['verification', '--unknown-option'],
    ['generation', 'unknown-product'],
    ['artifacts'], ['artifacts', 'migrate-storage', '--batch', '0'],
])
def test_invalid_arguments_fail_before_loading_handlers(monkeypatch, arguments):
    from unittest.mock import Mock

    from common import runtime
    from prophet import cli

    run = Mock()
    monkeypatch.setattr(runtime, 'run_command', run)
    with pytest.raises(SystemExit) as error:
        cli.main(arguments)
    assert error.value.code == 2
    run.assert_not_called()
