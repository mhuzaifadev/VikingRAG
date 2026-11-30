"""Poll FastAPI request disconnect and set a cancel event."""

from __future__ import annotations

import asyncio

from fastapi import Request


async def watch_disconnect(
    request: Request,
    cancel_event: asyncio.Event,
    *,
    interval_seconds: float = 0.5,
) -> None:
    """Set ``cancel_event`` when the client disconnects."""
    try:
        while not cancel_event.is_set():
            if await request.is_disconnected():
                cancel_event.set()
                return
            await asyncio.sleep(interval_seconds)
    except asyncio.CancelledError:
        return
