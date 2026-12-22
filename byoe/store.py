"""SQLite index over parsed sessions: events (FTS5), turns, findings, cases, runs."""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import sqlite3
from pathlib import Path
from typing import Any, Iterable, Sequence, Iterable, Sequence

from .model import KIND_PROMPT, Session, Turn, build_turns

SCHEMA_VERSION = 3

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;

CREATE TABLE IF NOT EXISTS sessions (
  id                TEXT PRIMARY KEY,
  harness           TEXT NOT NULL,
  path              TEXT NOT NULL UNIQUE,
  project           TEXT,
  cwd               TEXT,
  title             TEXT,
  started_at        TEXT,
  ended_at          TEXT,
  models            TEXT,
  model             TEXT,
  branch            TEXT,
  version           TEXT,
  origin            TEXT,
  origin_path       TEXT,
  reported_cost_usd REAL,
  cost_usd          REAL,
  input_tokens      INTEGER DEFAULT 0,
  output_tokens     INTEGER DEFAULT 0,
  cache_read        INTEGER DEFAULT 0,
  cache_write       INTEGER DEFAULT 0,
  thinking          INTEGER DEFAULT 0,
  n_events          INTEGER DEFAULT 0,
  n_turns           INTEGER DEFAULT 0,
  content_hash      TEXT,
  file_size         INTEGER,
  file_mtime        REAL,
  indexed_at        TEXT
);
CREATE INDEX IF NOT EXISTS idx_sessions_project ON sessions(project);
CREATE INDEX IF NOT EXISTS idx_sessions_harness ON sessions(harness);
CREATE INDEX IF NOT EXISTS idx_sessions_started ON sessions(started_at);
CREATE INDEX IF NOT EXISTS idx_sessions_hash ON sessions(content_hash);

CREATE TABLE IF NOT EXISTS events (
  id        INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id TEXT NOT NULL,
  seq       INTEGER NOT NULL,
  role      TEXT,
  kind      TEXT,
  ts        TEXT,
  tool      TEXT,
  text      TEXT,
  is_error  INTEGER DEFAULT 0,
  sidechain INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_events_session ON events(session_id, seq);

-- External-content FTS over `events` with triggers: keeps inserts, deletes and
-- re-indexes consistent without recomputing rowids (a contentless table cannot
-- delete a row without being handed its original text).
CREATE VIRTUAL TABLE IF NOT EXISTS events_fts USING fts5(
  text, content='events', content_rowid='id', tokenize='porter unicode61'
);
CREATE TRIGGER IF NOT EXISTS events_ai AFTER INSERT ON events BEGIN
  INSERT INTO events_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS events_ad AFTER DELETE ON events BEGIN
  INSERT INTO events_fts(events_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;
CREATE TRIGGER IF NOT EXISTS events_au AFTER UPDATE ON events BEGIN
  INSERT INTO events_fts(events_fts, rowid, text) VALUES ('delete', old.id, old.text);
  INSERT INTO events_fts(rowid, text) VALUES (new.id, new.text);
END;

CREATE TABLE IF NOT EXISTS turns (
  session_id   TEXT NOT NULL,
  idx          INTEGER NOT NULL,
  prompt       TEXT,
  final_text   TEXT,
  n_tool_calls INTEGER DEFAULT 0,
  n_errors     INTEGER DEFAULT 0,
  n_interrupts INTEGER DEFAULT 0,
  cost         REAL,
  PRIMARY KEY (session_id, idx)
);

CREATE TABLE IF NOT EXISTS findings (
  id          INTEGER PRIMARY KEY AUTOINCREMENT,
  fkey        TEXT,
  session_id  TEXT NOT NULL,
  turn        INTEGER NOT NULL,
  signal      TEXT NOT NULL,
  severity    INTEGER NOT NULL,
  confidence  TEXT NOT NULL,
  title       TEXT,
  prompt      TEXT,
  evidence    TEXT,
  checks      TEXT,
  created_at  TEXT
);
CREATE INDEX IF NOT EXISTS idx_findings_signal ON findings(signal, severity DESC);
CREATE INDEX IF NOT EXISTS idx_findings_fkey ON findings(fkey);
CREATE INDEX IF NOT EXISTS idx_findings_session ON findings(session_id, turn);

CREATE TABLE IF NOT EXISTS cases (
  slug           TEXT PRIMARY KEY,
  path           TEXT NOT NULL,
  title          TEXT,
  signal         TEXT,
  source_session TEXT,
  source_turn    INTEGER,
  created_at     TEXT
);

CREATE TABLE IF NOT EXISTS runs (
  id          INTEGER PRIMARY KEY AUTOINCREMENT,
  case_slug   TEXT NOT NULL,
  target      TEXT NOT NULL,
  model       TEXT NOT NULL,
  rep         INTEGER DEFAULT 1,
  passed      INTEGER,
  score       REAL,
  checks      TEXT,
  cost        REAL,
  input_tokens INTEGER DEFAULT 0,
  output_tokens INTEGER DEFAULT 0,
  cache_read  INTEGER DEFAULT 0,
  duration_ms INTEGER,
  n_tool_calls INTEGER DEFAULT 0,
  status      TEXT,
  error       TEXT,
  trace_path  TEXT,
  started_at  TEXT,
  batch       TEXT
);
CREATE INDEX IF NOT EXISTS idx_runs_case ON runs(case_slug, target);
CREATE INDEX IF NOT EXISTS idx_runs_batch ON runs(batch);

-- Named baselines live in the same DB so `gate` works without a checked-in file.
CREATE TABLE IF NOT EXISTS baselines (
  name        TEXT PRIMARY KEY,
  payload     TEXT NOT NULL,
  created_at  TEXT NOT NULL
);
"""


def primary_model(session: Session) -> str | None:
    """First real model the session used; harnesses also log placeholders."""
    for model in session.models:
        name = (model or "").strip()
        if name and name.lower() not in ("<synthetic>", "unknown", "default"):
            return name.split("/")[-1]
    return session.models[0] if session.models else None


def session_cost(session: Session) -> float | None:
    """Reported spend if the harness priced the session, else price its tokens."""
    from . import pricing

    reported = session.reported_cost_usd
    if reported:
        return float(reported)
    return pricing.estimate(session.models, session.usage)


def _target_label(harness: str, model: str | None) -> str:
    """`claude` + `haiku` -> `claude:haiku`; the label every table and baseline uses."""
    return f"{harness}:{model}" if model else harness


def merge_checks(blobs: Iterable[Any]) -> dict[str, dict[str, Any]]:
    """Collapse per-rep check results into a pass rate per check name.

    A check that passes 3 of 5 reps is 0.6, not "passed": the rate is what makes a
    flaky rubric line visible in a gate instead of hiding behind a boolean.
    """
    counts: dict[str, dict[str, Any]] = {}
    for blob in blobs:
        if not blob:
            continue
        try:
            items = json.loads(blob) if isinstance(blob, (str, bytes)) else blob
        except (json.JSONDecodeError, TypeError):
            continue
        for item in items or []:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or item.get("kind") or "?")
            slot = counts.setdefault(name, {"kind": item.get("kind") or "",
                                            "passed": 0, "total": 0, "detail": ""})
            slot["total"] += 1
            if item.get("passed"):
                slot["passed"] += 1
            elif not slot["detail"]:
                slot["detail"] = str(item.get("detail") or "")[:200]
    return {name: {"kind": v["kind"], "rate": v["passed"] / v["total"],
                   "passed": v["passed"], "total": v["total"], "detail": v["detail"]}
            for name, v in counts.items() if v["total"]}


def now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def default_db() -> Path:
    home = Path(os.environ.get("BYOE_HOME", "~/.byoe")).expanduser()
    return Path(os.environ.get("BYOE_DB", home / "byoe.db")).expanduser()


def content_hash(session: Session) -> str:
    first = next((e.text for e in session.events if e.kind == KIND_PROMPT), "")
    minute = (session.started_at or "")[:16]
    blob = f"{session.cwd}|{minute}|{first[:400]}".encode("utf-8", "replace")
    return hashlib.sha256(blob).hexdigest()[:32]


class Store:
    def __init__(self, path: Path | str | None = None):
        self.path = Path(path).expanduser() if path else default_db()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path))
        self.db.row_factory = sqlite3.Row
        self._migrate()

    def _migrate(self) -> None:
        """Rebuild on schema drift. The corpus is cheap to re-fetch (reindex), and a
        half-migrated index would give wrong answers, which is worse."""
        self.db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        row = self.db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='sessions'").fetchone()
        if row is not None:
            version = self.db.execute(
                "SELECT value FROM meta WHERE key='schema_version'").fetchone()
            if version is None or int(version[0]) != SCHEMA_VERSION:
                for table in ("events_fts", "events", "turns", "findings", "cases", "runs", "sessions"):
                    self.db.execute(f"DROP TABLE IF EXISTS {table}")
                self.db.commit()
        self.db.executescript(SCHEMA)
        self.db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('schema_version', ?)",
                        (str(SCHEMA_VERSION),))
        self.db.commit()

    def close(self) -> None:
        self.db.close()

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # ---------------------------------------------------------------- sessions
    def file_state(self, path: Path) -> sqlite3.Row | None:
        cur = self.db.execute(
            "SELECT path, file_size, file_mtime, content_hash FROM sessions WHERE path = ?", (str(path),)
        )
        return cur.fetchone()

    def hash_exists(self, h: str, exclude_path: Path) -> bool:
        cur = self.db.execute(
            "SELECT 1 FROM sessions WHERE content_hash = ? AND path != ?", (h, str(exclude_path))
        )
        return cur.fetchone() is not None

    def drop_session(self, session_id: str) -> None:
        """Remove one session; the FTS triggers keep the index in step."""
        for table in ("events", "turns", "findings"):
            self.db.execute(f"DELETE FROM {table} WHERE session_id = ?", (session_id,))
        self.db.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        self.db.commit()

    def upsert_session(self, session: Session, findings: Sequence[Any] = (), turns: Sequence[Turn] = ()) -> None:
        existing = self.db.execute("SELECT id FROM sessions WHERE path = ?", (session.path,)).fetchone()
        if existing:
            self.drop_session(existing["id"])
        meta = session.meta
        st = Path(session.path).stat()
        usage = meta["usage"]
        self.db.execute(
            """INSERT OR REPLACE INTO sessions (id, harness, path, project, cwd, title, started_at,
                 ended_at, models, model, branch, version, origin, origin_path, reported_cost_usd,
                 cost_usd, input_tokens, output_tokens, cache_read, cache_write, thinking, n_events,
                 n_turns, content_hash, file_size, file_mtime, indexed_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                session.id, session.harness, session.path, session.project, session.cwd, session.title,
                session.started_at, session.ended_at, json.dumps(session.models),
                primary_model(session), session.branch,
                session.version, session.origin, session.origin_path, session.reported_cost_usd,
                session_cost(session), usage["input"], usage["output"], usage["cache_read"], usage["cache_write"],
                usage["thinking"], len(session.events), len(turns), content_hash(session),
                st.st_size, st.st_mtime, now(),
            ),
        )
        rows = [
            (session.id, e.seq, e.role, e.kind, e.ts, e.tool, e.search_text,
             1 if e.is_error else 0, 1 if e.sidechain else 0)
            for e in session.events
        ]
        self.db.executemany(
            """INSERT INTO events (session_id, seq, role, kind, ts, tool, text, is_error, sidechain)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            rows,
        )
        self.db.executemany(
            """INSERT INTO turns (session_id, idx, prompt, final_text, n_tool_calls, n_errors,
                 n_interrupts, cost) VALUES (?,?,?,?,?,?,?,?)""",
            [
                (session.id, t.index, t.prompt.text, t.final_text, len(t.tool_calls),
                 sum(1 for e in t.tool_results if e.is_error), len(t.interrupts),
                 _turn_cost(session, t))
                for t in turns
            ],
        )
        if findings:
            self.db.executemany(
                """INSERT INTO findings (fkey, session_id, turn, signal, severity, confidence, title,
                     prompt, evidence, checks, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                [
                    (finding_key(session.id, f.signal, f.turn), session.id, f.turn, f.signal,
                     f.severity, f.confidence, f.title, f.prompt,
                     json.dumps(f.evidence, ensure_ascii=False),
                     json.dumps(f.checks, ensure_ascii=False), now())
                    for f in findings
                ],
            )
        self.db.commit()

    # ---------------------------------------------------------------- queries
    def session(self, session_id: str) -> sqlite3.Row | None:
        return self.db.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()

    def sessions(self, where: str = "", params: Iterable[Any] = (), limit: int | None = None) -> list[sqlite3.Row]:
        sql = "SELECT * FROM sessions"
        if where:
            sql += f" WHERE {where}"
        sql += " ORDER BY started_at DESC"
        if limit:
            sql += f" LIMIT {int(limit)}"
        return list(self.db.execute(sql, tuple(params)))

    def findings(
        self,
        signals: Sequence[str] | None = None,
        min_severity: int = 0,
        project: str | None = None,
        since: str | None = None,
        limit: int = 50,
        finding: int | str | None = None,
    ) -> list[sqlite3.Row]:
        clauses: list[str] = []
        params: list[Any] = []
        if finding is not None:
            if isinstance(finding, int) or str(finding).isdigit():
                clauses.append("f.id = ?")
                params.append(int(finding))
            else:
                clauses.append("f.fkey = ?")
                params.append(str(finding))
        if signals:
            clauses.append(f"f.signal IN ({','.join('?' * len(signals))})")
            params.extend(signals)
        if min_severity:
            clauses.append("f.severity >= ?")
            params.append(min_severity)
        if project:
            clauses.append("s.project LIKE ?")
            params.append(f"%{project}%")
        if since:
            clauses.append("s.started_at >= ?")
            params.append(since)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = (
            "SELECT f.*, s.harness, s.project, s.models, s.started_at, s.title AS session_title, s.path "
            "FROM findings f JOIN sessions s ON s.id = f.session_id" + where +
            " ORDER BY f.severity DESC, s.started_at DESC"
        )
        if finding is None:
            sql += f" LIMIT {int(limit)}"
        return list(self.db.execute(sql, params))

    def signal_counts(self, project: str | None = None) -> list[sqlite3.Row]:
        if project:
            return list(self.db.execute(
                "SELECT f.signal, COUNT(*) n, MAX(f.severity) sev FROM findings f "
                "JOIN sessions s ON s.id = f.session_id WHERE s.project LIKE ? GROUP BY f.signal "
                "ORDER BY n DESC", (f"%{project}%",)))
        return list(self.db.execute(
            "SELECT signal, COUNT(*) n, MAX(severity) sev FROM findings GROUP BY signal ORDER BY n DESC"))

    def search(self, query: str, limit: int = 20) -> list[dict[str, Any]]:
        """Full-text search; the query is treated as literal words, not FTS syntax.

        `events_fts` is contentless, so the snippet is built from the stored event
        text instead of sqlite's snippet(), which needs the content column.
        """
        rows = self.db.execute(
            """SELECT e.session_id, e.seq, e.role, e.kind, e.tool, e.ts, e.text,
                      s.project, s.started_at
               FROM events_fts JOIN events e ON e.id = events_fts.rowid
               JOIN sessions s ON s.id = e.session_id
               WHERE events_fts MATCH ? ORDER BY rank LIMIT ?""",
            (_fts_query(query), limit),
        ).fetchall()
        terms = [w for w in query.replace('"', " ").split() if w]
        return [{**dict(r), "snip": _highlight(r["text"] or "", terms)} for r in rows]

    def stats(self) -> dict[str, Any]:
        row = self.db.execute(
            """SELECT COUNT(*) n, SUM(input_tokens) i, SUM(output_tokens) o, SUM(cache_read) cr,
                      SUM(cache_write) cw, SUM(cost_usd) cost, SUM(n_events) ev
               FROM sessions""").fetchone()
        per_harness = list(self.db.execute(
            """SELECT harness, COUNT(*) n, SUM(input_tokens) i, SUM(output_tokens) o,
                      SUM(cache_read) cr, SUM(cache_write) cw, SUM(cost_usd) cost,
                      SUM(n_events) ev, SUM(n_turns) turns
               FROM sessions GROUP BY harness ORDER BY n DESC"""))
        return {"totals": dict(row), "by_harness": [dict(r) for r in per_harness]}

    def cost_rollup(self, group_by: str = "project") -> list[sqlite3.Row]:
        col = {"project": "project", "model": "model", "harness": "harness",
               "day": "substr(started_at,1,10)", "session": "id"}[group_by]
        return list(self.db.execute(
            f"""SELECT {col} AS bucket, COUNT(*) sessions, SUM(input_tokens) input_tokens,
                       SUM(output_tokens) output_tokens, SUM(cache_read) cache_read,
                       SUM(cache_write) cache_write, SUM(cost_usd) cost_usd,
                       SUM(n_events) events, SUM(n_turns) turns
                FROM sessions WHERE started_at IS NOT NULL GROUP BY bucket ORDER BY cost_usd DESC"""))

    # ---------------------------------------------------------------- cases/runs
    def register_case(self, case: Any) -> None:
        self.db.execute(
            """INSERT OR REPLACE INTO cases (slug, path, title, signal, source_session, source_turn, created_at)
               VALUES (?,?,?,?,?,?,?)""",
            (case.slug, str(case.path), case.title, case.signal, case.source_session, case.source_turn, now()),
        )
        self.db.commit()

    def cases(self) -> list[sqlite3.Row]:
        return list(self.db.execute("SELECT * FROM cases ORDER BY created_at DESC"))

    def latest_runs(self) -> list[dict[str, Any]]:
        """Aggregate the newest bench invocation per target x case.

        Runs are grouped by their `batch` id, not by timestamp: a suite takes
        minutes, so `started_at` differs across the cases of one invocation and
        would split a single bench into fragments.
        """
        rows = self.db.execute(
            "SELECT case_slug, target, model, batch FROM runs ORDER BY id DESC"
        ).fetchall()
        newest: dict[tuple[str, str], tuple[str, str]] = {}
        for r in rows:
            key = (_target_label(r["target"], r["model"]), r["case_slug"])
            # Rows arrive newest-first, so the first batch seen for a key is current.
            newest.setdefault(key, (r["batch"] or r["status"] or "", r["target"]))
        out: list[dict[str, Any]] = []
        for (target, case), (batch, harness) in newest.items():
            rows_n = self.db.execute(
                """SELECT passed, score, cost, checks FROM runs
                   WHERE case_slug = ? AND COALESCE(batch, '') = ?
                     AND (? = model OR ? = target || ':' || model)""",
                (case, batch, target, target),
            ).fetchall()
            if not rows_n:
                continue
            out.append({
                "target": target, "case": case, "runs": len(rows_n),
                "pass_rate": sum(1 for r in rows_n if r["passed"]) / len(rows_n),
                "score": sum(float(r["score"] or 0) for r in rows_n) / len(rows_n),
                "cost_per_run": sum(float(r["cost"] or 0) for r in rows_n) / len(rows_n),
                "checks": merge_checks(r["checks"] for r in rows_n),
            })
        return out

    def save_baseline(self, name: str, payload: dict[str, Any]) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO baselines (name, payload, created_at) VALUES (?,?,?)",
            (name, json.dumps(payload, ensure_ascii=False), now()),
        )
        self.db.commit()

    def load_baseline(self, name: str) -> dict[str, Any] | None:
        row = self.db.execute(
            "SELECT payload FROM baselines WHERE name = ?", (name,)).fetchone()
        return json.loads(row["payload"]) if row else None

    def baseline_names(self) -> list[sqlite3.Row]:
        return list(self.db.execute(
            "SELECT name, created_at FROM baselines ORDER BY created_at DESC"))

    def delete_baseline(self, name: str) -> bool:
        cur = self.db.execute("DELETE FROM baselines WHERE name = ?", (name,))
        self.db.commit()
        return bool(cur.rowcount)

    def record_run(self, **kw: Any) -> int:
        """Insert one run and return its row id, so a bench can aggregate only its own."""
        cols = ("case_slug", "target", "model", "rep", "passed", "score", "checks", "cost",
                "input_tokens", "output_tokens", "cache_read", "duration_ms", "n_tool_calls",
                "status", "error", "trace_path", "started_at", "batch")
        kw.setdefault("started_at", now())
        cur = self.db.execute(
            f"INSERT INTO runs ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
            tuple(kw.get(c) for c in cols),
        )
        self.db.commit()
        return int(cur.lastrowid or 0)

    def runs(self, case_slug: str | None = None,
             ids: Sequence[int] | None = None) -> list[sqlite3.Row]:
        if ids is not None:
            if not ids:
                return []
            marks = ",".join("?" * len(ids))
            return list(self.db.execute(
                f"SELECT * FROM runs WHERE id IN ({marks}) ORDER BY id", tuple(ids)))
        if case_slug:
            return list(self.db.execute(
                "SELECT * FROM runs WHERE case_slug = ? ORDER BY id", (case_slug,)))
        return list(self.db.execute("SELECT * FROM runs ORDER BY id"))


def _turn_cost(session: Session, turn: Turn) -> float:
    from . import pricing

    usage = turn.usage
    if usage.cost_usd:
        return usage.cost_usd
    est = pricing.estimate(session.models, usage)
    if est:
        return est
    # One session-level price split by each turn's share of output tokens keeps
    # turns comparable when only the harness total is known.
    if session.reported_cost_usd and session.usage.output:
        return session.reported_cost_usd * usage.output / session.usage.output
    return 0.0


def _fts_query(query: str) -> str:
    """Quote every term so `rm -rf` and `foo:bar` do not parse as FTS operators."""
    terms = [t.replace('"', '""') for t in query.replace('"', " ").split() if t.strip()]
    return " ".join(f'"{t}"' for t in terms) or '""'


def _highlight(text: str, terms: Sequence[str], width: int = 160) -> str:
    low = text.lower()
    at = min((low.find(t.lower()) for t in terms if low.find(t.lower()) >= 0), default=0)
    start = max(0, at - width // 3)
    snip = text[start:start + width].replace("\n", " ")
    out = []
    pattern = re.compile("|".join(re.escape(t) for t in terms), re.I) if terms else None
    for chunk in (pattern.split(snip) if pattern else [snip]):
        out.append(chunk)
    return ("…" if start else "") + snip + ("…" if start + width < len(text) else "")


def finding_key(session_id: str, signal: str, turn: int) -> str:
    """Stable handle for a finding.

    Row ids change on every reindex, so tools and notes must reference this:
    the same misbehaviour in the same turn of the same session keeps its key.
    """
    blob = f"{session_id}|{signal}|{turn}".encode()
    return hashlib.sha1(blob).hexdigest()[:12]


def index_path(store: Store, path: Path, force: bool = False,
               include_live: bool = False, live_window_s: int = 120
               ) -> tuple[str, list[Any], list[Turn]]:
    """Parse one session file, detect signals, and store it. Returns (status, findings, turns)."""
    from . import adapters, live
    from .signals import detect_all

    # `include_live` overrides the heuristics but never BYOE's own session.
    if live.is_own(path) or (not include_live
                            and live.is_active(path, window_s=live_window_s)):
        return "live", [], []
    st = path.stat()
    prior = store.file_state(path)
    if prior and not force and prior["file_size"] == st.st_size and abs(prior["file_mtime"] - st.st_mtime) < 1:
        return "skipped", [], []
    session = adapters.parse(path)
    h = content_hash(session)
    if store.hash_exists(h, path):
        return "duplicate", [], []
    turns = build_turns(session)
    findings = detect_all(session, turns)
    store.upsert_session(session, findings, turns)
    return "indexed", findings, turns
