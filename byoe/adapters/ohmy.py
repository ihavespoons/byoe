"""oh-my-pi (omp) adapter.

Session format (verified against ~/.omp/agent/sessions/<dir>/*.jsonl, v3):
  {"type":"session","id","timestamp","cwd","title",...}
  {"type":"title"|"title_change", ...}
  {"type":"model_change","model":"anthropic/claude-opus-5-5"}
  {"type":"message","message":{role, content, model, provider, usage, timestamp}}
     role user      -> content is a string; agent-injected text starts with "<tag>"
     role assistant -> content is a block list: text | thinking | toolCall{id,name,arguments}
     role toolResult-> content is a block list; toolName/toolCallId/isError
  {"type":"custom","customType":"foreign_session_import","data":{source,sourcePath,...}}
  {"type":"agent_start"|"turn_start"|"turn_end"|"agent_end"}

Traps handled here:
  * usage.cost is often all-zero (auth/subscription) -> keep reported 0 but expose
    tokens; cost accounting falls back to the pricing table upstream.
  * imported Claude sessions carry a foreign_session_import marker; the same
    conversation exists natively in ~/.claude, so the index dedupes by content hash.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable

from ..model import (
    KIND_INTERRUPT,
    KIND_META,
    KIND_PROMPT,
    KIND_TEXT,
    KIND_THINKING,
    KIND_TOOL_CALL,
    KIND_TOOL_RESULT,
    Event,
    Session,
    Usage,
)
from . import iter_json_lines

INTERRUPT_RE = re.compile(r"^\[Request interrupted by user[^\]]*\]")
INJECTED_TAGS = ("<task-id>", "<task-notification>", "<tools-used-before-summary>", "<note>")


def _usage(msg: dict[str, Any]) -> Usage | None:
    u = msg.get("usage")
    if not isinstance(u, dict):
        return None
    cost = u.get("cost") or {}
    total = cost.get("total") if isinstance(cost, dict) else None
    return Usage(
        input=int(u.get("input") or 0),
        output=int(u.get("output") or 0),
        cache_read=int(u.get("cacheRead") or 0),
        cache_write=int(u.get("cacheWrite") or 0),
        cost_usd=float(total) if total else None,
    )


def _blocks(content: Any) -> list[dict[str, Any]]:
    return [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []


def parse(path: Path) -> Session:
    session = Session(id=path.stem, harness="omp", path=str(path))
    parse_rows(iter_json_lines(path), session)
    session.project = session.cwd or _project_of(path)
    return session


def parse_stream(rows: Iterable[dict[str, Any]], session: Session) -> Session:
    """Parse `--mode json` rows.

    omp emits each message twice: `message_start` (streaming preamble, zeroed
    usage) then `message_end` (final content + real usage), plus per-delta
    `message_update` rows. Only `message_end` is authoritative.
    """
    return parse_rows(rows, session)


def parse_rows(rows: Iterable[dict[str, Any]], session: Session) -> Session:
    seq = 0
    for row in rows:
        session.line_count += 1
        rtype = row.get("type")

        if rtype == "session":
            session.id = str(row.get("id") or session.id)
            session.cwd = str(row.get("cwd") or "")
            session.title = str(row.get("title") or "")
            session.started_at = row.get("timestamp")
            session.version = str(row.get("version") or "") or None
            continue
        if rtype == "title":
            session.title = session.title or str(row.get("title") or "")
            continue
        if rtype == "title_change":
            session.title = str(row.get("title") or session.title)
            continue
        if rtype == "model_change":
            _note_model(session, row.get("model"))
            continue
        if rtype == "custom":
            if row.get("customType") == "foreign_session_import":
                data = row.get("data") or {}
                session.origin = "imported"
                session.origin_path = str(data.get("sourcePath") or "") or None
            continue
        if rtype not in ("message", "message_end"):
            # message_start/message_update are streaming partials; `message` is the
            # saved-session row and `message_end` its headless-mode equivalent.
            continue

        msg = row.get("message") or {}
        role = msg.get("role")
        ts = _iso(msg.get("timestamp")) or row.get("timestamp")
        usage = _usage(msg)
        _note_model(session, msg.get("model"))

        if role == "user":
            content = msg.get("content")
            if isinstance(content, str):
                text = content
            else:
                text = "\n".join(str(b.get("text") or "") for b in _blocks(content)
                                 if b.get("type") == "text")
            stripped = (text or "").strip()
            if not stripped:
                continue
            seq += 1
            if INTERRUPT_RE.match(stripped):
                session.add(Event(seq, "user", KIND_INTERRUPT, stripped, ts=ts, raw_type="message"))
            elif stripped.startswith(INJECTED_TAGS):
                session.add(Event(seq, "user", KIND_META, stripped, ts=ts, raw_type="message"))
            else:
                session.add(Event(seq, "user", KIND_PROMPT, stripped, ts=ts,
                                  meta={"source": msg.get("attribution") or "typed"}, raw_type="message"))
            continue

        if role == "assistant":
            counted = False
            for block in _blocks(msg.get("content")):
                btype = block.get("type")
                seq += 1
                if btype == "text":
                    ev = Event(seq, "assistant", KIND_TEXT, str(block.get("text") or ""), ts=ts,
                               raw_type="message")
                elif btype == "thinking":
                    ev = Event(seq, "assistant", KIND_THINKING, str(block.get("thinking") or ""),
                               ts=ts, raw_type="message")
                elif btype == "toolCall":
                    args = block.get("arguments")
                    ev = Event(seq, "assistant", KIND_TOOL_CALL, ts=ts,
                               tool=str(block.get("name") or ""),
                               tool_input=args if isinstance(args, dict) else {},
                               tool_call_id=str(block.get("id") or ""), raw_type="message")
                else:
                    continue
                if usage and not counted:
                    ev.usage = usage
                    counted = True
                session.add(ev)
            continue

        if role == "toolResult":
            parts = []
            for block in _blocks(msg.get("content")):
                if block.get("type") == "text":
                    parts.append(str(block.get("text") or ""))
                elif block.get("type") == "image":
                    parts.append("[image]")
            seq += 1
            session.add(Event(seq, "tool", KIND_TOOL_RESULT, "\n".join(parts), ts=ts,
                              tool=str(msg.get("toolName") or ""),
                              tool_call_id=str(msg.get("toolCallId") or ""),
                              is_error=bool(msg.get("isError")), raw_type="message"))
            continue

    return session


def _note_model(session: Session, model: Any) -> None:
    """Provider forms ("anthropic/claude-opus-5-5") and bare ids are one model."""
    if not model:
        return
    name = str(model)
    base = name.split("/")[-1]
    for known in session.models:
        if known == name or known.split("/")[-1] == base:
            return
    session.models.append(name)


def _iso(ts: Any) -> str | None:
    if isinstance(ts, (int, float)):
        import datetime as _dt

        return _dt.datetime.fromtimestamp(ts / 1000, _dt.timezone.utc).isoformat()
    return None


def _project_of(path: Path) -> str:
    # ~/.omp/agent/sessions/-Code-personal-bead/<ts>_<uuid>.jsonl
    return path.parent.name.replace("-", "/")
