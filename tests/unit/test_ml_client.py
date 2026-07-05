"""ML client: streaming parse, soft/hard timeouts, error taxonomy.

Uses the in-process FakeMLTransport (true streaming with delays), so the
double-timeout logic is exercised for real, just at millisecond scale.
"""

import time

import pytest

from app.ml.client import MLClient, MLServiceError, MLTimeoutError
from tests.fakes import FakeMLTransport

CTX = {"geo": "PAR", "user_id": "alice"}


def make_client(profile: str, soft: float = 0.12, hard: float = 0.25) -> MLClient:
    return MLClient(
        base_url="http://fake-ml",
        model="gpt-oss-20b",
        soft_timeout_s=soft,
        hard_timeout_s=hard,
        transport=FakeMLTransport(profile),
    )


async def test_healthy_full_response():
    client = make_client("healthy")
    resp = await client.recommend("hotels", CTX, limit=8)
    assert len(resp.items) == 8
    assert resp.partial is False
    assert resp.items[0].rank == 1
    # confidence resolved from retrieval_score (0.92), not self-reported (~1.0)
    assert resp.items[0].confidence == pytest.approx(0.92, abs=0.01)
    await client.aclose()


async def test_soft_timeout_keeps_partial():
    client = make_client("slow_partial")
    started = time.monotonic()
    resp = await client.recommend("hotels", CTX, limit=8)
    elapsed = time.monotonic() - started
    assert resp.partial is True
    assert len(resp.items) == 3  # what arrived before the stall
    # returned around the soft deadline, well before hard
    assert elapsed < 0.24, f"soft timeout did not fire early enough: {elapsed:.3f}s"
    await client.aclose()


async def test_hard_timeout_with_no_items():
    client = make_client("dead_slow")
    started = time.monotonic()
    with pytest.raises(MLTimeoutError):
        await client.recommend("hotels", CTX, limit=8)
    elapsed = time.monotonic() - started
    assert 0.24 <= elapsed < 0.6, f"hard timeout at wrong moment: {elapsed:.3f}s"
    await client.aclose()


async def test_5xx_raises_service_error():
    client = make_client("error")
    with pytest.raises(MLServiceError):
        await client.recommend("hotels", CTX, limit=8)
    await client.aclose()


async def test_low_conf_scores_come_through():
    client = make_client("low_conf")
    resp = await client.recommend("hotels", CTX, limit=8)
    assert all(it.confidence < 0.55 for it in resp.items)
    await client.aclose()
