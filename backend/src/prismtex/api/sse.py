"""Server-sent events: a Turn's envelopes as `text/event-stream` (agent design §9.1, §9.5).

Each envelope is one frame, `id: <seq>`, `event: <type>`, `data: <json>`. A
comment line, `: keepalive`, goes out whenever no event has been sent for
`keepalive_s`, so proxies keep the connection open. A client that goes away
ends only the response: the generator stops reading the Turn's events, and
the Turn itself runs on.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncGenerator, AsyncIterator
from typing import Any, Final

import anyio
from starlette.responses import StreamingResponse

from prismtex.agent.events import Envelope

KEEPALIVE_S: Final = 15.0
KEEPALIVE_FRAME: Final = ": keepalive\n\n"
# No caching, no compression in a proxy (`no-transform`), no buffering in nginx.
SSE_HEADERS: Final = {"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"}


def sse(events: AsyncIterator[Envelope], *, keepalive_s: float = KEEPALIVE_S) -> StreamingResponse:
    """Stream `events` as SSE frames, with a keepalive comment after each quiet `keepalive_s`."""
    return StreamingResponse(
        frames(events, keepalive_s=keepalive_s),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )


async def frames(
    events: AsyncIterator[Envelope], *, keepalive_s: float = KEEPALIVE_S
) -> AsyncGenerator[str]:
    """The SSE text of `events`, ending when they end.

    The next envelope is awaited in its own task, so a keepalive can be sent
    while it is pending without cancelling the wait. When the response is
    cancelled (the client went away), that task is cancelled and `events`
    closed, under a shield so the cleanup itself is not cut short.
    """
    pending: asyncio.Task[Envelope | None] | None = None
    try:
        while True:
            if pending is None:
                pending = asyncio.ensure_future(_next(events))
            done, _ = await asyncio.wait({pending}, timeout=keepalive_s)
            if not done:
                yield KEEPALIVE_FRAME
                continue
            envelope = pending.result()
            pending = None
            if envelope is None:
                return
            yield envelope.to_sse()
    finally:
        with anyio.CancelScope(shield=True):
            if pending is not None:
                pending.cancel()
                with contextlib.suppress(BaseException):
                    await pending
            await _close(events)


async def _next(events: AsyncIterator[Envelope]) -> Envelope | None:
    """The next envelope, or None once `events` is exhausted."""
    return await anext(events, None)


async def _close(events: AsyncIterator[Envelope]) -> None:
    aclose: Any = getattr(events, "aclose", None)
    if aclose is not None:
        with contextlib.suppress(Exception):
            await aclose()
