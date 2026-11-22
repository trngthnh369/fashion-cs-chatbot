"""``FakeLLM``: a keyless ``LLMClient`` for Tier 1 tests.

Two sources, checked in order:

1. A scripted queue (``script``): each call pops the next entry, which is either a
   content value or an ``LLMError`` to raise. Use it for error-path tests.
2. A replay store keyed by a hash of the request: recorded structured or text
   responses, saved as JSON so they can be checked into ``tests/`` fixtures.

A request with no scripted entry and no recording raises ``ReplayMiss``, so a test
never silently gets an empty answer.

The replay key hashes system, messages, tier, effort and the schema identity
(qualified name plus a hash of its JSON schema, so a changed schema misses instead
of replaying a stale answer). ``max_tokens`` and ``timeout_s`` are excluded on
purpose: they bound the call, they do not change what a good answer is.
"""

from __future__ import annotations

import hashlib
import json
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from fashioncs.llm.port import (
    LLMError,
    LLMInvalidOutput,
    LLMRequest,
    LLMResult,
    ToolCall,
    ToolSpec,
    ToolStep,
    ToolTurn,
    Usage,
)

FAKE_MODEL = "fake-llm"
TEXT_SCHEMA = "__text__"
TOOLS_SCHEMA = "__tools__"


class ReplayMiss(LLMError):
    """No scripted entry and no recording for this request."""


class ReplayFileError(ValueError):
    """A replay store file is malformed."""


def schema_id(schema: type[BaseModel]) -> str:
    """Schema identity for the replay key: qualified name plus a JSON-schema hash."""
    digest = hashlib.sha256(
        json.dumps(schema.model_json_schema(), sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    return f"{schema.__module__}.{schema.__qualname__}@{digest}"


def request_key(request: LLMRequest, schema_name: str) -> str:
    """Stable hash of everything that changes the model's answer."""
    payload = {
        "system": request.system,
        "messages": [[m.role, m.content] for m in request.messages],
        "tier": request.tier.value,
        "effort": request.effort,
        "schema": schema_name,
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def tools_key(tools: tuple[ToolSpec, ...], steps: tuple[ToolStep, ...]) -> str:
    """The tool set and the loop so far, as part of the replay key."""
    payload = {
        "tools": [[t.name, schema_id(t.input_schema)] for t in tools],
        "steps": [
            [
                [[c.call_id, c.name, dict(c.arguments)] for c in s.turn.calls],
                [[o.call_id, o.content, o.is_error] for o in s.outcomes],
            ]
            for s in steps
        ],
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return f"{TOOLS_SCHEMA}@{hashlib.sha256(canonical.encode('utf-8')).hexdigest()}"


@dataclass(frozen=True, slots=True)
class Recording:
    """One recorded response: JSON-able content plus its usage."""

    content: Any
    usage: Usage


def _zero_usage() -> Usage:
    return Usage(
        input_tokens=0,
        output_tokens=0,
        cache_read_tokens=0,
        cache_write_tokens=0,
        model=FAKE_MODEL,
        latency_ms=0,
    )


class FakeLLM:
    """Scripted and replaying ``LLMClient``."""

    def __init__(
        self,
        *,
        script: list[Any] | None = None,
        recordings: dict[str, Recording] | None = None,
    ) -> None:
        self._script: deque[Any] = deque(script or [])
        self._recordings: dict[str, Recording] = dict(recordings or {})
        self.calls: list[tuple[LLMRequest, str]] = []
        self.tool_requests: list[
            tuple[LLMRequest, tuple[ToolSpec, ...], tuple[ToolStep, ...]]
        ] = []

    @classmethod
    def from_file(cls, path: Path) -> FakeLLM:
        """Load recordings saved by ``save``."""
        raw = json.loads(path.read_text(encoding="utf-8"))
        try:
            recordings = {
                key: Recording(content=entry["content"], usage=Usage(**entry["usage"]))
                for key, entry in raw.items()
            }
        except (KeyError, TypeError) as exc:
            raise ReplayFileError(f"malformed replay store {path}: {exc}") from exc
        return cls(recordings=recordings)

    @property
    def remaining(self) -> int:
        """Scripted entries not yet consumed (a script that ran short or long)."""
        return len(self._script)

    def save(self, path: Path) -> None:
        """Write recordings as stable, diff-friendly JSON."""
        data = {
            key: {"content": rec.content, "usage": asdict(rec.usage)}
            for key, rec in sorted(self._recordings.items())
        }
        # Write then rename, so an interrupted save never leaves half a fixture.
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(
            json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        tmp.replace(path)

    def record(
        self,
        request: LLMRequest,
        content: BaseModel | str,
        *,
        schema: type[BaseModel] | None = None,
        usage: Usage | None = None,
    ) -> None:
        """Store a response for ``request`` (structured when ``schema`` is given)."""
        schema_name = schema_id(schema) if schema is not None else TEXT_SCHEMA
        stored = (
            content.model_dump(mode="json")
            if isinstance(content, BaseModel)
            else content
        )
        self._recordings[request_key(request, schema_name)] = Recording(
            content=stored, usage=usage or _zero_usage()
        )

    async def structured[T: BaseModel](
        self, request: LLMRequest, schema: type[T]
    ) -> LLMResult[T]:
        content, usage = self._next(request, schema_id(schema))
        if isinstance(content, schema):
            return LLMResult(content=content, usage=usage)
        try:
            value = schema.model_validate(content)
        except ValidationError as exc:
            # Same error type the real adapter raises, so tests take the prod path.
            raise LLMInvalidOutput(
                f"replayed output failed validation: {exc.error_count()} error(s)",
                model=usage.model,
            ) from exc
        return LLMResult(content=value, usage=usage)

    async def text(self, request: LLMRequest) -> LLMResult[str]:
        content, usage = self._next(request, TEXT_SCHEMA)
        if not isinstance(content, str):
            raise TypeError(f"text() expected a str, got {type(content).__name__}")
        return LLMResult(content=content, usage=usage)

    async def tool_step(
        self,
        request: LLMRequest,
        tools: tuple[ToolSpec, ...],
        steps: tuple[ToolStep, ...] = (),
    ) -> LLMResult[ToolTurn]:
        """A scripted ``ToolTurn`` or ``{"calls": [...]}``, keyed by the loop so far."""
        self.tool_requests.append((request, tools, steps))
        content, usage = self._next(request, tools_key(tools, steps))
        if isinstance(content, ToolTurn):
            return LLMResult(content=content, usage=usage)
        try:
            calls = tuple(
                ToolCall(
                    call_id=str(c["call_id"]),
                    name=str(c["name"]),
                    arguments=dict(c["arguments"]),
                )
                for c in content["calls"]
            )
        except (KeyError, TypeError) as exc:
            raise LLMInvalidOutput(f"replayed tool turn is malformed: {exc}") from exc
        return LLMResult(content=ToolTurn(calls=calls), usage=usage)

    async def aclose(self) -> None:
        """Nothing to release."""

    def _next(self, request: LLMRequest, schema_name: str) -> tuple[Any, Usage]:
        self.calls.append((request, schema_name))
        if self._script:
            entry = self._script.popleft()
            if isinstance(entry, LLMError):
                raise entry
            return entry, _zero_usage()
        key = request_key(request, schema_name)
        recording = self._recordings.get(key)
        if recording is None:
            raise ReplayMiss(f"no recording for {schema_name} request {key[:12]}")
        return recording.content, recording.usage
