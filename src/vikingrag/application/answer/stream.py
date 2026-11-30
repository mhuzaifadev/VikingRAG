"""Coarse SSE / async-iterator progress events for answers."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class StreamEventType(StrEnum):
    TRACE = "trace"
    EVIDENCE = "evidence"
    ANSWER = "answer"
    ERROR = "error"
    DONE = "done"


@dataclass(frozen=True, slots=True)
class StreamEvent:
    type: StreamEventType
    data: dict[str, Any] = field(default_factory=dict)

    def to_sse(self) -> str:
        payload = json.dumps(self.data, default=str, separators=(",", ":"))
        return f"event: {self.type.value}\ndata: {payload}\n\n"


def format_sse_bytes(event: StreamEvent) -> bytes:
    return event.to_sse().encode("utf-8")
