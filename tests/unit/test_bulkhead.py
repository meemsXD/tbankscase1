import asyncio

import pytest

from app.resilience.bulkhead import Bulkhead, BulkheadFullError


async def test_rejects_when_full_instead_of_queueing():
    bh = Bulkhead(1)
    entered = asyncio.Event()
    release = asyncio.Event()

    async def occupant():
        async with bh:
            entered.set()
            await release.wait()

    task = asyncio.create_task(occupant())
    await entered.wait()

    # second caller must be rejected immediately, not queued
    with pytest.raises(BulkheadFullError):
        async with bh:
            pass  # pragma: no cover

    release.set()
    await task

    # slot released -> works again
    async with bh:
        assert True


async def test_concurrent_capacity():
    bh = Bulkhead(3)
    inside = 0
    peak = 0

    async def worker():
        nonlocal inside, peak
        try:
            async with bh:
                inside += 1
                peak = max(peak, inside)
                await asyncio.sleep(0.01)
                inside -= 1
                return True
        except BulkheadFullError:
            return False

    results = await asyncio.gather(*(worker() for _ in range(10)))
    assert peak <= 3
    assert any(results) and not all(results)  # some served, some shed
