"""Verify published forecasts against later observations."""
import asyncio
import json
from contextlib import AsyncExitStack
from time import monotonic


async def run(args):
    from prophet.config import load_config
    from prophet.db.locks import verification_lock
    from prophet.execution import ShutdownRequested, supervise
    from prophet.services.verification import verify

    timeout = load_config().verification_timeout_seconds
    budget = asyncio.timeout(timeout)
    try:
        with supervise():
            deadline = monotonic() + timeout
            # Bound lock acquisition and scoring, then release acquired locks outside the timer.
            async with AsyncExitStack() as locks, budget:
                writer = await locks.enter_async_context(verification_lock())
                result = await verify(args.product, writer=writer, deadline=deadline)
    except ShutdownRequested:
        raise SystemExit(130)
    except TimeoutError:
        if budget.expired():
            raise TimeoutError(f'Forecast verification for {args.product} exceeded {timeout:g}s') from None
        raise
    print(json.dumps(result, default=str, indent=2, allow_nan=False))
