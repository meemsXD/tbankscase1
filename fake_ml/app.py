"""Fake ML service: OpenAI-compatible streaming endpoint with behavior profiles.

Runs as a container in docker-compose (stand-in for gpt-oss-20b serving).
Behavior profile priority: `X-Fake-Profile` header > FAKE_ML_PROFILE env >
"healthy". Profiles are defined in fake_ml/profiles.py.

Examples:
    curl -N localhost:8001/chat/completions -d '...'                      # healthy
    FAKE_ML_PROFILE=error uvicorn fake_ml.app:app                          # ML down
    curl -H 'X-Fake-Profile: slow_partial' ...                             # slow ML
"""

from __future__ import annotations

import asyncio
import itertools
import os
from collections.abc import AsyncIterator
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from fake_ml.profiles import build_plan, parse_request

app = FastAPI(title="fake-ml")
_call_counter = itertools.count()


@app.post("/chat/completions")
@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> Any:
    body = await request.json()
    profile = request.headers.get("X-Fake-Profile") or os.environ.get(
        "FAKE_ML_PROFILE", "healthy"
    )
    surface, geo, limit = parse_request(body)
    plan = build_plan(profile, surface, geo, limit, call_index=next(_call_counter))

    if plan.status != 200:
        return JSONResponse({"error": "injected failure"}, status_code=plan.status)

    async def stream() -> AsyncIterator[str]:
        for delay, chunk in plan.events:
            if delay > 0:
                await asyncio.sleep(delay)
            if chunk:
                yield chunk

    return StreamingResponse(stream(), media_type="text/event-stream")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}
