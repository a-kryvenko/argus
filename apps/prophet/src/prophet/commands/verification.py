"""Verify published forecasts against later observations."""
import asyncio
from contextlib import AsyncExitStack
import json
from time import monotonic


async def run(args):
    from prophet.services.verification import verify
    from prophet.config import load_config
    from prophet.execution import supervise, ShutdownRequested
    from prophet.db.locks import verification_lock

    config = load_config()
    timeout = config.verification_timeout_seconds
    budget = asyncio.timeout(timeout)
    try:
        with supervise(config.shutdown_grace_seconds):
            deadline = monotonic() + timeout
            # Bound lock acquisition and scoring, then release acquired locks outside the timer.
            async with AsyncExitStack() as locks:
                async with budget:
                    writer = await locks.enter_async_context(verification_lock())
                    result = await verify(args.product, writer=writer, deadline=deadline)
    except ShutdownRequested:
        raise SystemExit(130)
    except TimeoutError:
        if budget.expired():
            raise TimeoutError(f'Forecast verification for {args.product} exceeded {timeout:g}s') from None
        raise
    print(json.dumps(result, default=str, indent=2, allow_nan=False))
