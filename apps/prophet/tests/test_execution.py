"""Process lifetime and database ownership, including abnormal model exits."""
import asyncio
import multiprocessing
import os
import signal
import threading
import time

import pytest
from prophet.execution import ShutdownRequested, before_dispatch, execute, supervise


def test_spawn_does_not_inherit_writer_and_is_reaped():
    before = {child.pid for child in multiprocessing.active_children()}
    assert execute(os.getpid) != os.getpid()
    assert {child.pid for child in multiprocessing.active_children()} == before


@pytest.mark.parametrize('target,args,match', [
    (int, ('invalid',), 'invalid literal'),
    (os._exit, (7,), 'without a result'),
])
def test_failed_process_never_returns_success(target, args, match):
    with pytest.raises(RuntimeError, match=match):
        execute(target, *args)
    assert execute(int, '12') == 12


def test_timeout_terminates_and_reaps_process():
    before = {child.pid for child in multiprocessing.active_children()}
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        execute(time.sleep, 30, timeout_seconds=0.2)
    assert time.monotonic()-started < 5
    assert {child.pid for child in multiprocessing.active_children()} == before


def test_termination_interrupts_calculation_thread_and_prevents_next_dispatch():
    async def calculate():
        await asyncio.to_thread(execute, time.sleep, 30)

    before = {child.pid for child in multiprocessing.active_children()}
    started = time.monotonic()
    with supervise():
        timer = threading.Timer(0.5, os.kill, (os.getpid(), signal.SIGTERM))
        timer.start()
        try:
            with pytest.raises(ShutdownRequested):
                asyncio.run(calculate())
            with pytest.raises(ShutdownRequested):
                before_dispatch()
        finally:
            timer.join()
    assert time.monotonic()-started < 5
    assert {child.pid for child in multiprocessing.active_children()} == before
    before_dispatch()
