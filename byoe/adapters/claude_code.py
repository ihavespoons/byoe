"""Claude Code adapter.

Session format (verified against ~/.claude/projects/*/*.jsonl, v2.1.x):
  {"type":"assistant","message":{id,role,content[],usage,model,...},"timestamp",...}
  {"type":"user","message":{role,content:str|block[]},"origin":{"kind":"human"},
   "promptSource":"typed"|"queued","permissionDecision":{...},"toolUseResult":{...}}
  {"type":"attachment","attachment":{type, ...}}
  {"type":"system","subtype":"turn_duration"|"stop_hook_summary", ...}
  {"type":"cost-state","totalCostUSD":float,"modelUsage":{model:{...}}}
  {"type":"ai-title","aiTitle":str}
  plus request-body noise: api-request, api-request-blob, file-history-*, atis-latch,
  mode, permission-mode, queue-operation, tools-used, last-prompt.

Traps handled here:
  * assistant rows are duplicated (same message.id twice, identical usage) -> dedupe,
    otherwise token/cost totals double.
  * api-request-blob rows hold a second copy of the whole conversation -> skipped by
    the shared line iterator before JSON parsing.
  * tool results arrive on `user` rows; those are not human prompts.
  * interrupts are `user` rows whose text is "[Request interrupted by user...]".
"""

from __future__ import annotations

import hashlib
import json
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
# Synthetic user text Claude Code injects around tool results / interrupts.
SYNTHETIC_PREFIXES = (
    "[Request interrupted",
    "<command-name>",
    "<command-message>",
    "<command-args>",
    "<local-command-stdout>",
    "Caveat: The messages below were generated",
)


def _usage(msg: dict[str, Any]) -> Usage | None:
    u = msg.get("usage")
    if not isinstance(u, dict):
        return None
    details = u.get("output_tokens_details") or {}
    return Usage(
        input=int(u.get("input_tokens") or 0),
        output=int(u.get("output_tokens") or 0),
        cache_read=int(u.get("cache_read_input_tokens") or 0),
        cache_write=int(u.get("cache_creation_input_tokens") or 0),
        thinking=int(details.get("thinking_tokens") or 0),
    )


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text":
            parts.append(str(block.get("text") or ""))
    return "\n".join(p for p in parts if p)


def _blocks(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, list):
        return [b for b in content if isinstance(b, dict)]
    return []


def parse(path: Path) -> Session:
    session = Session(id=_session_id(path) or path.stem, harness="claude", path=str(path))
    parse_rows(iter_json_lines(path), session)
    session.id = _session_id(path) or session.id
    session.project = session.cwd or _project_of(path)
    return session


def parse_stream(rows: Iterable[dict[str, Any]], session: Session) -> Session:
    """Parse `--output-format stream-json` rows (same shapes, no file path)."""
    parse_rows(rows, session)
    return session


def parse_rows(rows: Iterable[dict[str, Any]], session: Session) -> None:
    # A message id can appear on several rows (one per streamed block group), and a
    # re-logged row repeats one arbitrarily. Fingerprint blocks, not message ids.
    seen_blocks: dict[str, set[str]] = {}
    seq = 0
    pending_calls: dict[str, Event] = {}

    for row in rows:
        session.line_count += 1
        rtype = row.get("type")

        if rtype == "assistant":
            msg = row.get("message") or {}
            mid = str(msg.get("id") or row.get("uuid") or "")
            blocks = _blocks(msg.get("content"))
            seen = seen_blocks.setdefault(mid, set())
            fresh = [b for b in blocks if _fingerprint(b) not in seen]
            if mid and not fresh:
                continue
            for b in fresh:
                seen.add(_fingerprint(b))
            blocks = fresh
            model = msg.get("model")
            if model and model not in session.models:
                session.models.append(model)
            usage = _usage(msg)
            ts = row.get("timestamp")
            sidechain = bool(row.get("isSidechain"))
            for block in blocks:
                btype = block.get("type")
                seq += 1
                if btype == "text":
                    session.add(Event(seq, "assistant", KIND_TEXT, str(block.get("text") or ""),
                                      ts=ts, usage=usage, sidechain=sidechain, raw_type="assistant"))
                    usage = None  # count once per assistant message
                elif btype == "thinking":
                    session.add(Event(seq, "assistant", KIND_THINKING,
                                      str(block.get("thinking") or ""), ts=ts,
                                      sidechain=sidechain, raw_type="assistant"))
                elif btype == "tool_use":
                    call = Event(seq, "assistant", KIND_TOOL_CALL, ts=ts,
                                 tool=str(block.get("name") or ""),
                                 tool_input=block.get("input") if isinstance(block.get("input"), dict) else {},
                                 tool_call_id=str(block.get("id") or ""),
                                 sidechain=sidechain, raw_type="assistant")
                    if usage is not None:
                        call.usage = usage
                        usage = None
                    pending_calls[call.tool_call_id or ""] = call
                    session.add(call)

        elif rtype == "user":
            msg = row.get("message") or {}
            content = msg.get("content")
            ts = row.get("timestamp")
            origin = (row.get("origin") or {}).get("kind")
            human = origin == "human" or (origin is None and isinstance(content, str))
            if row.get("isMeta") or row.get("isCompactSummary"):
                human = False
            blocks = _blocks(content)

            # Tool results ride on user rows: pair them with their tool_use.
            for block in blocks:
                if block.get("type") != "tool_result":
                    continue
                seq += 1
                call_id = str(block.get("tool_use_id") or "")
                call = pending_calls.get(call_id)
                tur = row.get("toolUseResult")
                # Half of all tool_result blocks carry content:"" and put the real
                # payload in the sibling `toolUseResult` object (Bash stdout/stderr,
                # Edit patch, Read file, REPL value, LSP diagnostics). Reading only
                # the block loses the agent's output entirely and makes `is_error`
                # always false.
                text = _result_text(block.get("content")) or _payload_text(tur)
                ev = Event(
                    seq, "tool", KIND_TOOL_RESULT,
                    text=text,
                    ts=ts,
                    tool=call.tool if call else None,
                    tool_call_id=call_id,
                    is_error=bool(block.get("is_error")) or _is_failure(tur, call.tool if call else None),
                    sidechain=bool(row.get("isSidechain")),
                    raw_type="user",
                )
                decision = row.get("permissionDecision")
                if isinstance(decision, dict):
                    ev.meta["permission"] = decision.get("decision")
                session.add(ev)

            text = _text_of(content)
            if not text.strip() and isinstance(content, str):
                text = content
            stripped = text.strip()
            # Interrupt markers arrive on user rows with no `origin`, so they must
            # be classified before the human check discards them.
            if stripped and INTERRUPT_RE.match(stripped):
                seq += 1
                session.add(Event(seq, "user", KIND_INTERRUPT, stripped, ts=ts,
                                  meta={"interrupted": row.get("interruptedMessageId")},
                                  raw_type="user"))
                continue
            if not human:
                continue
            if stripped.startswith(SYNTHETIC_PREFIXES):
                seq += 1
                session.add(Event(seq, "user", KIND_META, stripped, ts=ts, raw_type="user"))
                continue
            if not stripped:
                continue
            seq += 1
            session.add(Event(seq, "user", KIND_PROMPT, stripped, ts=ts,
                              meta={"source": row.get("promptSource") or "typed"}, raw_type="user"))

        elif rtype == "attachment":
            att = row.get("attachment") or {}
            atype = att.get("type")
            if atype == "edited_text_file" and att.get("filename"):
                seq += 1
                session.add(Event(seq, "tool", KIND_META, str(att.get("filename")), ts=row.get("timestamp"),
                                  tool="Edit", meta={"attachment": atype}, raw_type="attachment"))
            continue

        elif rtype == "cost-state":
            cost = row.get("totalCostUSD")
            if cost is not None:
                session.reported_cost_usd = float(cost)
            continue

        elif rtype == "ai-title":
            title = row.get("aiTitle")
            if title and not session.title:
                session.title = str(title)
            continue

        elif rtype == "system":
            if not session.cwd:
                session.cwd = str(row.get("cwd") or "")
            if row.get("version") and not session.version:
                session.version = str(row.get("version"))
            continue

        if not session.cwd and isinstance(row.get("cwd"), str):
            session.cwd = row["cwd"]
        if not session.branch and isinstance(row.get("gitBranch"), str):
            session.branch = row["gitBranch"]
        if not session.version and isinstance(row.get("version"), str):
            session.version = row["version"]

    return None


def _payload_text(tur: Any) -> str:
    """Render a `toolUseResult` payload as the text the agent actually saw."""
    if tur is None:
        return ""
    if isinstance(tur, str):
        return tur
    if isinstance(tur, list):
        return _result_text(tur)
    if not isinstance(tur, dict):
        return str(tur)
    parts: list[str] = []
    stdout, stderr = tur.get("stdout"), tur.get("stderr")
    if isinstance(stdout, str) and stdout.strip():
        parts.append(stdout.rstrip())
    if isinstance(stderr, str) and stderr.strip():
        parts.append("stderr: " + stderr.rstrip())
    for key in ("content", "result", "value", "originalFile", "file"):
        val = tur.get(key)
        if isinstance(val, str) and val.strip():
            parts.append(val.rstrip())
        elif isinstance(val, list):
            rendered = _result_text(val)
            if rendered.strip():
                parts.append(rendered.rstrip())
    if not parts:
        # No obvious field: fall back to the structured payload, minus the parts
        # that merely echo the request back.
        slim = {k: v for k, v in tur.items()
                if k not in ("oldString", "newString", "structuredPatch", "userModified", "replaceAll")}
        try:
            parts.append(json.dumps(slim, ensure_ascii=False)[:2000])
        except (TypeError, ValueError):
            return ""
    if tur.get("interrupted"):
        parts.append("[interrupted]")
    if tur.get("timedOutAfterMs"):
        parts.append(f"[timed out after {tur['timedOutAfterMs']}ms]")
    return "\n".join(parts)


FAILURE_MARKERS = re.compile(
    r"(?:^|\n)\s*(?:Error|error|ERROR|Exception|Traceback|FAILED|fatal|AssertionError)"
    r"|\bexit code [1-9]|\bExit code [1-9]|\bcommand not found\b|\bNo such file or directory\b"
    r"|\bpermission denied\b|\bnot found\b", re.M)


def _is_failure(tur: Any, tool: str | None) -> bool:
    """Infer failure from the payload when the block carries no `is_error`."""
    if not isinstance(tur, dict):
        return False
    if tur.get("success") is False or tur.get("outcome") in ("error", "failed", "failure"):
        return True
    if tur.get("interrupted"):
        return True
    if any(tur.get(k) for k in ("error", "isError")):
        return True
    # Marker scanning is the last resort and only for empty stdout. A successful
    # `grep` whose matches contain "not found" is not a failed command.
    stdout = tur.get("stdout")
    if isinstance(stdout, str) and stdout.strip():
        return False
    return bool(FAILURE_MARKERS.search(_payload_text(tur)))


def _result_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text":
                    parts.append(str(block.get("text") or ""))
                elif block.get("type") == "image":
                    parts.append("[image]")
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts)
    return ""


def _project_of(path: Path) -> str:
    # ~/.claude/projects/<encoded-cwd>/<session>.jsonl ; dirs encode '/' as '-'
    return path.parent.name.replace("-Users-", "/Users/").replace("-", "/")


def _fingerprint(block: dict[str, Any]) -> str:
    btype = block.get("type")
    if btype == "text":
        return "text:" + hashlib.sha1(str(block.get("text") or "").encode()).hexdigest()
    if btype == "thinking":
        return "think:" + str(block.get("signature") or "")[:64] + hashlib.sha1(
            str(block.get("thinking") or "").encode()).hexdigest()[:16]
    if btype == "tool_use":
        return "tool:" + str(block.get("id") or "")
    return btype + ":" + hashlib.sha1(json.dumps(block, sort_keys=True).encode()).hexdigest()[:16]


def _session_id(path: Path) -> str | None:
    # File names are session UUIDs; ids are more useful than decorating them.
    stem = path.stem
    return stem if len(stem) >= 8 else None
