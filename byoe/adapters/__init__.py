"""Harness adapters: parse each harness's on-disk session format into `Session`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

from ..model import Session


class ParseError(Exception):
    pass


def iter_json_lines(path: Path) -> Iterator[dict[str, Any]]:
    """Yield parsed JSON objects, skipping blank/garbage lines.

    Cheap prefilter: session files hold huge request-body blobs that we never
    need, so lines whose head names one of them are dropped before json.loads.
    """
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if len(line) < 3 or line[0] != "{":
                continue
            head = line[:160]
            if '"api-request-blob"' in head or '"file-history-snapshot"' in head:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                yield obj


def register_adapter(harness: str):
    from . import claude_code, ohmy

    return {"claude": claude_code.parse, "claude-code": claude_code.parse, "omp": ohmy.parse}[harness]


def detect_harness(path: Path) -> str | None:
    """Infer the harness from a session file's location or first lines."""
    s = str(path)
    if "/.omp/agent/sessions/" in s:
        return "omp"
    if "/.claude/projects/" in s:
        return "claude"
    # Sniff the first rows' *keys*: substring tests on raw text miss any file whose
    # JSON has spaces after colons (hand-written fixtures, other writers).
    try:
        for row in iter_json_lines(path):
            rtype = row.get("type")
            if rtype == "session" and "cwd" in row:
                return "omp"
            if rtype == "custom" and row.get("customType"):
                return "omp"
            msg = row.get("message")
            if isinstance(msg, dict) and msg.get("role") in ("toolResult",):
                return "omp"
            if "parentUuid" in row or "sessionId" in row or "session_id" in row:
                return "claude"
            if rtype in ("assistant", "user") and isinstance(msg, dict) and "content" in msg:
                return "claude"
            if len(row) > 12:
                break
    except OSError:
        return None
    return None


def parse(path: Path, harness: str | None = None) -> Session:
    harness = harness or detect_harness(path)
    if harness is None:
        raise ParseError(f"cannot determine harness for {path}")
    session = register_adapter(harness)(path)
    session.harness = harness if harness != "claude-code" else "claude"
    return session


CANDIDATE_GLOBS = {
    "claude": [".claude/projects/*/*.jsonl"],
    "omp": [".omp/agent/sessions/*/*.jsonl"],
}


def discover(harnesses: list[str] | None = None, roots: list[str] | None = None) -> list[Path]:
    """Find session files for the requested harnesses (or all known ones)."""
    out: list[Path] = []
    seen: set[Path] = set()
    if roots:
        for root in roots:
            p = Path(root).expanduser()
            if p.is_file() and p not in seen:
                seen.add(p)
                out.append(p)
            elif p.is_dir():
                for f in p.rglob("*.jsonl"):
                    if f not in seen:
                        seen.add(f)
                        out.append(f)
        return sorted(out)
    home = Path.home()
    for harness in harnesses or list(CANDIDATE_GLOBS):
        for pattern in CANDIDATE_GLOBS[harness]:
            for f in sorted(home.glob(pattern)):
                if f not in seen:
                    seen.add(f)
                    out.append(f)
    return out
