"""Supervise bounded child tasks; generation keeps its writer in the caller."""
import logging
import multiprocessing
import signal
import threading
import traceback
from contextlib import contextmanager
from contextvars import ContextVar
from time import monotonic


class ShutdownRequested(BaseException):
    """Stop the command without dispatching more work."""


_stopped = ContextVar('prophet_shutdown', default=None)


def before_dispatch():
    stopped = _stopped.get()
    if stopped is not None and stopped.is_set():
        raise ShutdownRequested('Prophet shutdown requested')


@contextmanager
def supervise():
    """Turn termination signals into an event which interrupts running calculations."""
    stopped = threading.Event()
    token = _stopped.set(stopped)
    previous = {sig: signal.signal(sig, lambda *_: stopped.set())
                for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        yield stopped
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        _stopped.reset(token)


def _invoke(sender, target, args, kwargs):
    try:
        # Group SIGINT belongs to the coordinator, which terminates this process.
        # Spawn never inherits a writer connection.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
        sender.send((True, target(*args, **kwargs)))
    except BaseException:  # noqa: BLE001 - every child failure is reported to the parent.
        sender.send((False, traceback.format_exc()))
    finally:
        sender.close()


def execute(target, *args, timeout_seconds=540, **kwargs):
    before_dispatch()
    context = multiprocessing.get_context('spawn')
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_invoke, args=(sender, target, args, kwargs))
    deadline = monotonic() + timeout_seconds

    def check():
        before_dispatch()
        if monotonic() >= deadline:
            raise TimeoutError(f'Calculation exceeded {timeout_seconds}s')

    try:
        process.start()
        sender.close()
        try:
            while not receiver.poll(0.1):
                check()
            succeeded, result = receiver.recv()
        except EOFError as exc:
            raise RuntimeError('Calculation process exited without a result') from exc
        while process.is_alive():
            process.join(timeout=0.1)
            check()
        if process.exitcode != 0 or not succeeded:
            raise RuntimeError(f'Calculation process failed ({process.exitcode}): {result}')
        return result
    finally:
        sender.close()
        receiver.close()
        if process.pid is not None:
            if process.is_alive():
                process.terminate()
                process.join(timeout=2)
                if process.is_alive():
                    process.kill()
                    process.join()
            process.close()
