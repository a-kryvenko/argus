"""Run the Go observation API against a test database."""
import selectors
import subprocess
from contextlib import contextmanager
from pathlib import Path

CLIO_ROOT = Path(__file__).resolve().parents[2] / 'apps/clio'


def migrate_clio(python, environment):
    subprocess.run(
        [python, '-m', 'alembic', '-c', str(CLIO_ROOT / 'alembic.ini'), 'upgrade', 'head'],
        env=environment, check=True, timeout=60,
    )


async def find_files(observation):
    """Read published files of one observation, newest first."""
    from clio.db.models.file_observation import FileObservation, FileState
    from clio.db.session import get_db_session
    from clio.files.storage import file_record, file_rows

    async with get_db_session(keep_connection=False) as session:
        rows = await session.execute(file_rows().where(
            FileObservation.observation == observation, FileObservation.state == FileState.READY,
        ).order_by(FileObservation.observed_at.desc()))
        return [file_record(row) for row in rows.mappings()]


@contextmanager
def clio_server(directory, environment):
    with go_http_server(directory, environment, CLIO_ROOT / 'api-go', 'clio-api',
                        'CLIO_HTTP_ADDR', 'Clio listening on ') as url:
        yield url


@contextmanager
def go_http_server(directory, environment, module, name, bind_setting, listen_message):
    binary = directory / name
    subprocess.run(['go', 'build', '-o', str(binary), '.'],
                   cwd=module, check=True, timeout=120)
    with subprocess.Popen([binary], env={**environment, bind_setting: '127.0.0.1:0'},
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process:
        failed = False
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                assert selector.select(timeout=10), 'Go API did not start'
                line = process.stdout.readline().rstrip()
            _, marker, address = line.partition(listen_message)
            assert marker, line
            yield f'http://{address}'
        except BaseException:
            failed = True
            raise
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            if failed:
                print(process.stdout.read(), end="")
