"""Exclude sessions that are still being written.

Indexing a live session is self-referential: BYOE is running inside that session,
so its own unfinished work becomes "findings" — including the very message that
announced BYOE. It is also unstable, since the file keeps growing.

Three independent signals, cheapest first:

1. **Own session** — the harness exports its session id/path to child processes
   (`PI_SESSION_FILE`, `PI_SESSION_ID`, `OMP_BASH_SESSION`, `CLAUDE_SESSION_ID`).
2. **A live owner** — a lock sidecar (omp) or a pid registry entry (Claude Code)
   naming the session, with that pid still running.
3. **Recent writes** — the file changed within `window_s`. Catches the appending
   file even when a harness publishes no ownership marker at all.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Iterable

# Any of these, when set, name the session by id; the first two also by path.
SELF_ID_ENV = ("PI_SESSION_ID", "CLAUDE_SESSION_ID", "OMP_BASH_SESSION")
SELF_PATH_ENV = ("PI_SESSION_FILE", "CLAUDE_SESSION_FILE")
UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)


def self_session_ids() -> set[str]:
    ids: set[str] = set()
    for key in SELF_ID_ENV:
        value = os.environ.get(key, "")
        for token in (value, *_parts(value)):
            ids.update(m.group(0) for m in UUID_RE.finditer(token))
    return ids


def _parts(value: str) -> list[str]:
    """`id@pid` (OMP_BASH_SESSION) and `id:pid` forms."""
    return re.split(r"[@:]", value) if value else []


def self_session_paths() -> set[str]:
    out: set[str] = set()
    for key in SELF_PATH_ENV:
        value = os.environ.get(key)
        if value:
            out.add(str(Path(value).expanduser().resolve()))
    return out


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def live_session_ids() -> set[str]:
    """Session ids owned by a running process, from harness registries."""
    ids = self_session_ids()
    # Claude Code: ~/.claude/sessions/<pid>.json holds {pid, sessionId}.
    registry = Path.home() / ".claude" / "sessions"
    if registry.is_dir():
        for entry in registry.glob("*.json"):
            try:
                row = json.loads(entry.read_text(encoding="utf-8", errors="replace"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(row, dict):
                continue
            pid, sid = row.get("pid"), str(row.get("sessionId") or "")
            if sid and isinstance(pid, int) and _pid_alive(pid):
                ids.add(sid.lower())
    return ids


def locked_session_ids(window_s: int = 120) -> set[str]:
    """omp writes `.<file>.jsonl.lock.os` beside a session while it is open.

    The sidecar is empty and is not always removed on exit, so an old lock proves
    nothing: only a lock touched within the window (i.e. a writer still at work)
    counts as ownership. Stale locks fall through to the mtime check.
    """
    ids: set[str] = set()
    root = Path.home() / ".omp" / "agent" / "sessions"
    if not root.is_dir():
        return ids
    now = time.time()
    for lock in root.glob("*/.?*.jsonl.lock*"):
        try:
            if now - lock.stat().st_mtime > window_s:
                continue
        except OSError:
            continue
        ids.update(m.group(0).lower() for m in UUID_RE.finditer(lock.name))
    return ids


def is_own(path: Path) -> bool:
    """Is this the session BYOE itself is running inside?"""
    if str(path.expanduser().resolve()) in self_session_paths():
        return True
    name_ids = {m.group(0).lower() for m in UUID_RE.finditer(path.name)}
    return bool(name_ids & self_session_ids())


def is_active(path: Path, window_s: int = 120, live_ids: set[str] | None = None,
              force_live: bool = False) -> str | None:
    """Why this file must be skipped, or None to index it.

    `force_live` (the --include-live escape hatch) only overrides the heuristics;
    BYOE's own session is always refused, because grading the transcript that wrote
    the grader is how it reports its own unfinished sentences as failures.
    """
    resolved = str(path.expanduser().resolve())
    if resolved in self_session_paths():
        return "own session (path)"
    name_ids = {m.group(0).lower() for m in UUID_RE.finditer(path.name)}
    if name_ids & self_session_ids():
        return "own session (id)"
    if force_live:
        return None
    ids = live_ids if live_ids is not None else (
        live_session_ids() | locked_session_ids(window_s=window_s))
    if name_ids & ids:
        return "live session (owner running)"
    try:
        age = time.time() - path.stat().st_mtime
    except OSError:
        return None
    if window_s > 0 and age < window_s:
        return f"live session (written {int(age)}s ago)"
    return None


def filter_active(paths: Iterable[Path], window_s: int = 120,
                  include_live: bool = False) -> tuple[list[Path], list[tuple[Path, str]]]:
    """Split candidate files into (indexable, skipped-with-reason)."""
    live = live_session_ids() | locked_session_ids(window_s=window_s)
    keep: list[Path] = []
    skipped: list[tuple[Path, str]] = []
    for path in paths:
        reason = is_active(path, window_s=window_s, live_ids=live, force_live=include_live)
        if reason:
            skipped.append((path, reason))
        else:
            keep.append(path)
    return keep, skipped
