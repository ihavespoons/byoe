"""Normalized, harness-agnostic session model.

Every adapter (claude-code, omp, ...) produces a `Session`: an ordered list of
`Event`s plus session-level metadata. Signals, cases and eval drafting all run
against this model, never against a harness format.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

# Tool result / assistant text stored in the index is truncated to this many
# chars. Enough to classify and to show a human, small enough to keep the index
# in the low-hundreds of MB for a multi-GB corpus.
MAX_TEXT = 8000

ROLE_USER = "user"
ROLE_ASSISTANT = "assistant"
ROLE_TOOL = "tool_result"
ROLE_SYSTEM = "system"
ROLE_META = "meta"

KIND_PROMPT = "prompt"
KIND_TEXT = "text"
KIND_THINKING = "thinking"
KIND_TOOL_CALL = "tool_call"
KIND_TOOL_RESULT = "tool_result"
KIND_INTERRUPT = "interrupt"
KIND_META = "meta"


@dataclass(slots=True)
class Usage:
    input: int = 0
    output: int = 0
    cache_read: int = 0
    cache_write: int = 0
    thinking: int = 0
    cost_usd: float | None = None

    def add(self, other: "Usage") -> None:
        self.input += other.input
        self.output += other.output
        self.cache_read += other.cache_read
        self.cache_write += other.cache_write
        self.thinking += other.thinking
        if other.cost_usd is not None:
            self.cost_usd = (self.cost_usd or 0.0) + other.cost_usd

    def as_dict(self) -> dict[str, Any]:
        return {
            "input": self.input,
            "output": self.output,
            "cache_read": self.cache_read,
            "cache_write": self.cache_write,
            "thinking": self.thinking,
            "total": self.input + self.output + self.cache_read + self.cache_write,
            "cost_usd": self.cost_usd,
        }


@dataclass(slots=True)
class Event:
    seq: int
    role: str
    kind: str
    text: str = ""
    ts: str | None = None
    tool: str | None = None
    tool_input: dict[str, Any] | None = None
    tool_call_id: str | None = None
    is_error: bool = False
    sidechain: bool = False
    usage: Usage | None = None
    raw_type: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def search_text(self) -> str:
        """Text as indexed: prose, plus a tool call's arguments (a `Bash` call's
        command lives in its input, not its text)."""
        if self.text:
            return self.truncated
        if self.tool:
            import json

            try:
                args = json.dumps(self.tool_input or {}, ensure_ascii=False, sort_keys=True)
            except (TypeError, ValueError):
                args = str(self.tool_input or "")
            body = f"{self.tool} {args}"
            return body if len(body) <= MAX_TEXT else body[:MAX_TEXT]
        return ""

    @property
    def truncated(self) -> str:
        return self.text if len(self.text) <= MAX_TEXT else self.text[:MAX_TEXT]


@dataclass(slots=True)
class Session:
    id: str
    harness: str
    path: str
    cwd: str = ""
    title: str = ""
    project: str = ""
    started_at: str | None = None
    ended_at: str | None = None
    models: list[str] = field(default_factory=list)
    branch: str | None = None
    version: str | None = None
    origin: str = "native"  # native | imported
    origin_path: str | None = None
    reported_cost_usd: float | None = None
    usage: Usage = field(default_factory=Usage)
    events: list[Event] = field(default_factory=list)
    line_count: int = 0

    def add(self, event: Event) -> None:
        if event.ts and not self.started_at:
            self.started_at = event.ts
        if event.ts:
            self.ended_at = event.ts
        if event.usage:
            self.usage.add(event.usage)
        self.events.append(event)

    @property
    def meta(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "harness": self.harness,
            "path": self.path,
            "cwd": self.cwd,
            "title": self.title,
            "project": self.project or self.cwd,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "models": self.models,
            "branch": self.branch,
            "version": self.version,
            "origin": self.origin,
            "origin_path": self.origin_path,
            "reported_cost_usd": self.reported_cost_usd,
            "usage": self.usage.as_dict(),
            "events": len(self.events),
        }


@dataclass(slots=True)
class Turn:
    """One human prompt plus everything the agent did until the next prompt."""

    index: int
    prompt: Event
    events: list[Event] = field(default_factory=list)
    interrupts: list[Event] = field(default_factory=list)
    steering: list[Event] = field(default_factory=list)

    @property
    def tool_calls(self) -> list[Event]:
        return [e for e in self.events if e.kind == KIND_TOOL_CALL]

    @property
    def tool_results(self) -> list[Event]:
        return [e for e in self.events if e.kind == KIND_TOOL_RESULT]

    @property
    def assistant_text(self) -> list[Event]:
        return [e for e in self.events if e.role == ROLE_ASSISTANT and e.kind == KIND_TEXT]

    @property
    def final_text(self) -> str:
        texts = self.assistant_text
        return texts[-1].text if texts else ""

    @property
    def usage(self) -> Usage:
        total = Usage()
        for e in self.events:
            if e.usage:
                total.add(e.usage)
        return total

    @property
    def sent(self) -> bool:
        """False for meta/turn-duration rows with no prompt text."""
        return bool(self.prompt.text.strip())


def build_turns(session: Session) -> list[Turn]:
    """Split events into turns at human prompts. Non-prompt leading events are
    attached to a synthetic turn whose prompt is empty."""
    turns: list[Turn] = []
    current: Turn | None = None
    for event in session.events:
        if event.kind == KIND_PROMPT:
            current = Turn(index=len(turns), prompt=event)
            turns.append(current)
            continue
        if current is None:
            current = Turn(index=0, prompt=Event(seq=-1, role=ROLE_USER, kind=KIND_META))
            turns.append(current)
        if event.kind == KIND_INTERRUPT:
            current.interrupts.append(event)
        elif event.role == ROLE_USER:
            current.steering.append(event)
        current.events.append(event)
    return turns


def iter_text(events: Iterable[Event]) -> str:
    return "\n".join(e.text for e in events if e.text)
