"""MCP server: expose the index and eval pipeline as agent-callable tools.

Transport is stdio with newline-delimited JSON-RPC 2.0, which is what MCP clients
(Claude Code, omp, any SDK) speak for a local server. No SDK dependency: the
protocol surface used here is `initialize`, `tools/list`, `tools/call`, plus
`ping`.

Register it with:

    claude mcp add byoe -- byoe mcp
    omp --only-mcp byoe            # once it is in settings
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

from . import __version__, adapters, cases as cases_mod, checks, gate, pricing, signals
from . import store as store_mod
from . import targets

PROTOCOL_VERSION = "2025-06-18"


@dataclass
class Tool:
    name: str
    description: str
    schema: dict[str, Any]
    handler: Callable[[dict[str, Any]], Any]


def _obj(props: dict[str, Any], required: Iterable[str] = ()) -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": list(required),
            "additionalProperties": False}


def _store(args: dict[str, Any]) -> store_mod.Store:
    return store_mod.Store(args.get("db"))


# ------------------------------------------------------------------ handlers
def t_signals(a: dict[str, Any]) -> Any:
    with _store(a) as st:
        counts = {r["signal"]: r for r in st.signal_counts(a.get("project"))}
    return [
        {"signal": name, "about": blurb, "why_it_matters": why,
         "count": int(counts[name]["n"]) if name in counts else 0,
         "max_severity": int(counts[name]["sev"]) if name in counts else 0}
        for name, blurb, why, _ in signals.DETECTORS
    ]


def t_findings(a: dict[str, Any]) -> Any:
    sig = a["signal"] if isinstance(a.get("signal"), list) else (
        [a["signal"]] if a.get("signal") else None)
    with _store(a) as st:
        rows = st.findings(signals=sig, min_severity=int(a.get("min_severity") or 0),
                           project=a.get("project"), since=a.get("since"),
                           limit=int(a.get("limit") or 20))
    return [_finding_summary(r) for r in rows]


def _finding_summary(r: Any) -> dict[str, Any]:
    return {
        "key": r["fkey"], "id": r["id"], "signal": r["signal"], "severity": r["severity"],
        "confidence": r["confidence"], "session": r["session_id"], "turn": r["turn"],
        "project": r["project"], "prompt": (r["prompt"] or "")[:600], "title": r["title"],
    }


def t_show_finding(a: dict[str, Any]) -> Any:
    with _store(a) as st:
        rows = st.findings(finding=a["id"])
        if not rows:
            return {"error": f"finding {a['id']} not found"}
        r = rows[0]
        turn = st.db.execute("SELECT final_text FROM turns WHERE session_id = ? AND idx = ?",
                             (r["session_id"], r["turn"])).fetchone()
        session = st.session(r["session_id"])
    return {
        **_finding_summary(r),
        "evidence": json.loads(r["evidence"] or "[]"),
        "checks": json.loads(r["checks"] or "[]"),
        "final_text": (turn["final_text"] or "")[:2000] if turn else "",
        "session_file": session["path"] if session else None,
        "models": json.loads(session["models"] or "[]") if session else [],
    }


def t_draft(a: dict[str, Any]) -> Any:
    out = Path(a.get("out") or "cases").expanduser()
    with _store(a) as st:
        rows = st.findings(finding=a["id"]) if a.get("id") else st.findings(
            signals=[a["signal"]] if a.get("signal") else None,
            min_severity=int(a.get("min_severity") or 2),
            limit=int(a.get("limit") or 5))
        if not rows:
            return {"error": "nothing to draft"}
        written = []
        for row in rows:
            case = cases_mod.draft(row, case_dir=out)
            st.register_case(case)
            written.append({"slug": case.slug, "path": str(cases_mod.write_case(case, out)),
                            "signal": case.signal, "prompt": case.prompt[:400],
                            "checks": [c.get("type") for c in case.checks]})
    return written


def t_search(a: dict[str, Any]) -> Any:
    with _store(a) as st:
        rows = st.search(str(a["query"]), int(a.get("limit") or 10))
    return [{k: r[k] for k in ("session_id", "seq", "role", "kind", "tool", "snip")} for r in rows]


def t_cost(a: dict[str, Any]) -> Any:
    with _store(a) as st:
        rows = st.cost_rollup(str(a.get("group_by") or "project"))
        stats = st.stats()
    return {"totals": stats["totals"],
            "by_harness": stats["by_harness"],
            "by_" + str(a.get("group_by") or "project"):
                [{k: r[k] for k in r.keys()} for r in rows[: int(a.get("limit") or 20)]]}


def t_cases(a: dict[str, Any]) -> Any:
    with _store(a) as st:
        rows = st.cases()
    return [{k: r[k] for k in ("slug", "title", "signal", "source_session", "source_turn", "path")}
            for r in rows]


def t_run_case(a: dict[str, Any]) -> Any:
    """Run one case file against one target and return the verdict per check."""
    case = cases_mod.Case.load(Path(str(a["case"])).expanduser())
    target = targets.Target.parse(str(a["target"]))
    judge = None
    if a.get("judge"):
        harness, _, model = str(a["judge"]).partition(":")
        from .judge import Judge

        judge = Judge(harness=harness or "claude", model=model or "claude-haiku-5-5")
    result = targets.run_case(case, target, Path(a["traces"]).expanduser() if a.get("traces") else None)
    cost = result.cost if result.cost is not None else pricing.estimate(
        [target.model], result.session.usage)
    verdict = checks.run_checks(case.checks, result.session.events, judge=judge,
                               cost_usd=cost, duration_ms=result.duration_ms,
                               workspace=str(result.workspace))
    payload = {
        "case": case.slug, "target": target.label, "passed": verdict.passed,
        "score": verdict.score, "checks": verdict.as_list(), "cost_usd": cost,
        "duration_ms": result.duration_ms, "exit_code": result.exit_code,
        "error": result.error, "trace": str(result.stdout_path),
    }
    import shutil

    shutil.rmtree(result.workspace, ignore_errors=True)
    return payload


def t_gate(a: dict[str, Any]) -> Any:
    """Gate the *latest runs per case* against the baseline, without re-running models."""
    with _store(a) as st:
        payload = st.load_baseline(str(a["baseline"])) if not Path(
            str(a["baseline"])).expanduser().is_file() else None
        if payload is not None:
            baseline = gate.Baseline.load_payload(payload, name=str(a["baseline"]))
        else:
            baseline = gate.Baseline.load(Path(str(a["baseline"])).expanduser())
        # One row per target x case: the most recent run for each.
        latest = st.latest_runs()
        result = gate.compare(baseline, latest, gate.Tolerances(
            max_pass_drop=float(a.get("max_pass_drop") or 0.05),
            max_cost_rise=float(a.get("max_cost_rise") or 0.25),
            min_pass_rate=float(a.get("min_pass_rate") or 0.0),
            ignore_cost=bool(a.get("ignore_cost"))))
    return result.as_dict()


def t_baselines(a: dict[str, Any]) -> Any:
    with _store(a) as st:
        return [dict(r) for r in st.baseline_names()]


def t_index(a: dict[str, Any]) -> Any:
    harnesses = a.get("harness")
    paths = adapters.discover(harnesses if isinstance(harnesses, list) else
                              ([harnesses] if harnesses else None), a.get("roots"))
    counts: dict[str, int] = {}
    findings = 0
    with _store(a) as st:
        for path in paths:
            found: list[Any] = []
            try:
                status, found, _ = store_mod.index_path(
                    st, path, force=bool(a.get("force")),
                    include_live=bool(a.get("include_live")),
                    live_window_s=int(a.get("live_window") or 120))
            except Exception:
                status = "failed"
            counts[status] = counts.get(status, 0) + 1
            findings += len(found)
    return {"files": len(paths), "findings": findings, **counts}


TOOLS: list[Tool] = [
    Tool("byoe_signals", "List BYOE misbehaviour detectors with hit counts for the indexed corpus.",
         _obj({"project": {"type": "string"}, "db": {"type": "string"}}), t_signals),
    Tool("byoe_findings",
         "List detected misbehaviour findings (where models behaved wrongly in real sessions).",
         _obj({"signal": {"type": "array", "items": {"type": "string"}},
               "min_severity": {"type": "integer", "minimum": 0, "maximum": 3},
               "project": {"type": "string"}, "since": {"type": "string"},
               "limit": {"type": "integer"}, "db": {"type": "string"}}), t_findings),
    Tool("byoe_show_finding", "Full evidence for one finding: prompt, transcript excerpt, checks.",
         _obj({"id": {"type": ["integer", "string"]}, "db": {"type": "string"}}, ["id"]),
         t_show_finding),
    Tool("byoe_draft_case", "Draft runnable eval case YAML from one finding or a signal.",
         _obj({"id": {"type": ["integer", "string"]}, "signal": {"type": "string"},
               "min_severity": {"type": "integer"}, "limit": {"type": "integer"},
               "out": {"type": "string"}, "db": {"type": "string"}}), t_draft),
    Tool("byoe_search", "Full-text search over every indexed session event.",
         _obj({"query": {"type": "string"}, "limit": {"type": "integer"}, "db": {"type": "string"}},
              ["query"]), t_search),
    Tool("byoe_cost", "Token and cost rollups: project, model, harness, day or session.",
         _obj({"group_by": {"type": "string", "enum": ["project", "model", "harness", "day", "session"]},
               "limit": {"type": "integer"}, "db": {"type": "string"}}), t_cost),
    Tool("byoe_cases", "List registered eval cases.",
         _obj({"db": {"type": "string"}}), t_cases),
    Tool("byoe_run_case", "Run one case YAML against one target (claude:<model> or omp:<model>).",
         _obj({"case": {"type": "string"}, "target": {"type": "string"},
               "judge": {"type": "string"}, "traces": {"type": "string"}, "db": {"type": "string"}},
              ["case", "target"]), t_run_case),
    Tool("byoe_gate",
         "Compare the latest bench runs against a saved baseline; reports regressions "
         "per target x case. Read-only.",
         _obj({"baseline": {"type": "string",
                            "description": "baseline name in the DB or a JSON path"},
               "max_pass_drop": {"type": "number"}, "max_cost_rise": {"type": "number"},
               "min_pass_rate": {"type": "number"}, "ignore_cost": {"type": "boolean"},
               "db": {"type": "string"}}, ["baseline"]), t_gate),
    Tool("byoe_baselines", "List saved baselines.", _obj({"db": {"type": "string"}}), t_baselines),
    Tool("byoe_index",
         "Index session files. Live/own sessions are skipped by default: indexing the "
         "session you are running in makes BYOE grade its own unfinished work.",
         _obj({"harness": {"type": "array", "items": {"type": "string"}},
               "roots": {"type": "array", "items": {"type": "string"}},
               "force": {"type": "boolean"},
               "include_live": {"type": "boolean",
                                "description": "also index sessions still being written"},
               "live_window": {"type": "integer"},
               "db": {"type": "string"}}), t_index),
]

BY_NAME = {t.name: t for t in TOOLS}


# ------------------------------------------------------------------ protocol
def _result(msg_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def _error(msg_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}


def handle(msg: dict[str, Any]) -> dict[str, Any] | None:
    """One JSON-RPC request in, one response out (None for notifications)."""
    method = msg.get("method")
    msg_id = msg.get("id")
    if msg_id is None and method != "initialize":
        return None  # notification: nothing to answer
    params = msg.get("params") or {}

    if method == "initialize":
        return _result(msg_id, {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "byoe", "version": __version__},
        })
    if method == "ping":
        return _result(msg_id, {})
    if method == "tools/list":
        return _result(msg_id, {"tools": [
            {"name": t.name, "description": t.description, "inputSchema": t.schema} for t in TOOLS]})
    if method == "tools/call":
        name = params.get("name")
        tool = BY_NAME.get(str(name))
        if tool is None:
            return _error(msg_id, -32602, f"unknown tool {name!r}")
        args = params.get("arguments") or {}
        if not isinstance(args, dict):
            return _error(msg_id, -32602, "arguments must be an object")
        try:
            payload = tool.handler(args)
        except Exception as exc:  # a tool error is content, not a protocol failure
            return _result(msg_id, {"content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}],
                                    "isError": True})
        return _result(msg_id, {"content": [{"type": "text",
                                             "text": json.dumps(payload, ensure_ascii=False,
                                                                default=str)}],
                                "isError": False})
    if method in ("resources/list", "prompts/list"):
        return _result(msg_id, {"resources": []} if method == "resources/list" else {"prompts": []})
    return _error(msg_id, -32601, f"method not found: {method}")


def serve(stdin=None, stdout=None) -> int:
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(msg, dict):
            continue
        response = handle(msg)
        if response is None:
            continue
        stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
        stdout.flush()
    return 0
