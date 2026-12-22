"""Command line entry point."""

from __future__ import annotations

import argparse
import glob as globmod
import json
import os
import shutil
import statistics
import sys
from pathlib import Path
from typing import Any, Sequence

from . import adapters, cases as cases_mod, checks, gate, pricing, report, signals
from . import store as store_mod, targets
from . import refine as refine_mod
from .judge import Judge


def _store(args: argparse.Namespace) -> store_mod.Store:
    return store_mod.Store(getattr(args, "db", None))


# --------------------------------------------------------------------- index
def cmd_index(args: argparse.Namespace) -> int:
    harnesses = [h.strip() for h in args.harness.split(",")] if args.harness else None
    paths = adapters.discover(harnesses, args.roots)
    if not paths:
        print("no session files found", file=sys.stderr)
        return 1
    con = report.console()
    counts = {"indexed": 0, "skipped": 0, "duplicate": 0, "failed": 0, "live": 0}
    total_findings = 0
    with _store(args) as st:
        for i, path in enumerate(paths, 1):
            try:
                status, findings, _turns = store_mod.index_path(
                    st, path, force=args.force, include_live=args.include_live,
                    live_window_s=args.live_window)
            except Exception as exc:  # keep going: one bad file must not stop the corpus
                counts["failed"] += 1
                if args.verbose:
                    con.print(f"[red]fail[/red] {path}: {exc}")
                continue
            counts[status] = counts.get(status, 0) + 1
            total_findings += len(findings)
            if args.verbose and status == "indexed":
                con.print(f"[green]indexed[/green] {path.name} ({len(findings)} findings)")
            elif args.progress and i % 25 == 0:
                con.print(f"… {i}/{len(paths)}")
    live_note = (f", [yellow]{counts['live']} live/own skipped[/yellow]"
                 if counts["live"] else "")
    con.print(f"[bold]{counts['indexed']}[/bold] indexed, {counts['skipped']} unchanged, "
              f"{counts['duplicate']} duplicate, {counts['failed']} failed{live_note} · "
              f"[bold]{total_findings}[/bold] findings")
    if counts["live"] and args.verbose:
        con.print("[dim]skipped live sessions are still being written; index them later "
                  "or pass --include-live to force it[/dim]")
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    con = report.console()
    with _store(args) as st:
        stats = st.stats()
    t = report.Table(title="indexed corpus", expand=True)
    for col in ("harness", "sessions", "events", "input", "output", "cache read", "cost"):
        t.add_column(col, justify="right" if col != "harness" else "left")
    for row in stats["by_harness"]:
        t.add_row(row["harness"], str(row["n"]), _num(row["ev"]), _num(row["i"]), _num(row["o"]),
                  _num(row["cr"]), f"${(row['cost'] or 0):.2f}")
    tot = stats["totals"]
    t.add_section()
    t.add_row("total", str(tot["n"] or 0), _num(tot["ev"]), _num(tot["i"]), _num(tot["o"]),
              _num(tot["cr"]), f"${(tot['cost'] or 0):.2f}")
    con.print(t)
    return 0


def _num(n: Any) -> str:
    return report.human(float(n or 0))


# -------------------------------------------------------------------- signals
def cmd_signals(args: argparse.Namespace) -> int:
    with _store(args) as st:
        counts = {r["signal"]: r for r in st.signal_counts(args.project)}
    t = report.Table(title="signals", show_header=True, expand=True)
    for col in ("signal", "count", "max sev", "what it means", "why it matters"):
        t.add_column(col, justify="right" if col in ("count", "max sev") else "left")
    for name, blurb, why, _ in signals.DETECTORS:
        row = counts.get(name)
        t.add_row(name, str(row["n"]) if row else "0",
                  report.SEV_LABEL.get(int(row["sev"]), "-") if row else "-", blurb, why)
    report.console().print(t)
    return 0


def cmd_findings(args: argparse.Namespace) -> int:
    sig = [s.strip() for s in args.signal.split(",")] if args.signal else None
    with _store(args) as st:
        rows = st.findings(signals=sig, min_severity=args.min_severity, project=args.project,
                           since=args.since, limit=args.limit)
    if args.json:
        print(report.dump_json([dict(r) for r in rows]))
        return 0
    if not rows:
        print("no findings; run `byoe index` first")
        return 0
    report.console(stderr=bool(args.json)).print(report.findings_table(rows, args.limit))
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    con = report.console()
    with _store(args) as st:
        rows = st.findings(finding=args.finding_id)
        if not rows:
            print(f"finding {args.finding_id} not found", file=sys.stderr)
            return 1
        row = rows[0]
        turn = st.db.execute(
            "SELECT * FROM turns WHERE session_id = ? AND idx = ?", (row["session_id"], row["turn"])
        ).fetchone()
        session = st.session(row["session_id"])
    con.print(f"[bold]{row['signal']}[/bold] · key [bold]{row['fkey']}[/bold] · severity "
              f"{report.SEV_LABEL.get(int(row['severity']), '?')} · confidence {row['confidence']}")
    con.print(f"session {row['session_id']} (turn {row['turn']}) · {row['project']} · {row['started_at']}")
    con.print(f"\n[bold]prompt[/bold]\n{row['prompt']}")
    ev = json.loads(row["evidence"] or "[]")
    if ev:
        con.print("\n[bold]evidence[/bold]")
        for e in ev:
            head = f"{e.get('role')}/{e.get('kind')}" + (f" {e['tool']}" if e.get("tool") else "")
            con.print(f"[dim]— {head}[/dim] {e.get('text', '')[:900]}")
    ch = json.loads(row["checks"] or "[]")
    if ch:
        con.print("\n[bold]drafted checks[/bold]")
        for c in ch:
            con.print(f"  · {c.get('type')} {c.get('name', '')}")
    if session:
        con.print(f"\n[dim]file: {session['path']}[/dim]")
    if turn:
        con.print(f"\n[bold]final assistant text[/bold]\n{(turn['final_text'] or '')[:1500]}")
    con.print(f"\nnext: byoe draft --from {row['fkey']} --out cases/")
    return 0


# --------------------------------------------------------------------- draft
def cmd_draft(args: argparse.Namespace) -> int:
    out = Path(args.out).expanduser()
    sig = [s.strip() for s in args.signal.split(",")] if args.signal else None
    with _store(args) as st:
        if args.from_:
            rows = st.findings(finding=args.from_)
        else:
            rows = st.findings(signals=sig, min_severity=args.min_severity, project=args.project,
                               limit=args.limit)
        if not rows:
            print("nothing to draft", file=sys.stderr)
            return 1
        judge = _judge_for(args) if args.refine else None
        if args.refine and judge is None:
            print("--refine needs a judge target: --judge claude:<model> or BYOE_JUDGE_TARGET",
                  file=sys.stderr)
            return 1
        written = []
        for row in rows:
            case = cases_mod.draft(row, case_dir=out)
            if judge is not None:
                case = refine_mod.refine(case, row, judge)
            path = cases_mod.write_case(case, out)
            st.register_case(case)
            written.append(path)
    for p in written:
        print(p)
    print(f"{len(written)} case(s) written to {out}")
    return 0


def cmd_cases(args: argparse.Namespace) -> int:
    con = report.console()
    with _store(args) as st:
        rows = st.cases()
    t = report.Table(title="cases", expand=True)
    for col in ("slug", "signal", "source", "path"):
        t.add_column(col)
    for r in rows:
        t.add_row(r["slug"], r["signal"], f"{r['source_session'] or ''}:{r['source_turn']}",
                  r["path"])
    con.print(t)
    if not rows:
        print("no cases registered; `byoe draft --from <id> --out cases/`")
    return 0


# ----------------------------------------------------------------------- run
def _load_cases(pattern: str) -> list[cases_mod.Case]:
    out: list[cases_mod.Case] = []
    for spec in pattern.split(","):
        matches = globmod.glob(spec) if any(c in spec for c in "*?[") else [spec]
        for m in matches:
            p = Path(m).expanduser()
            if p.is_dir():
                out.extend(cases_mod.Case.load(f) for f in sorted(p.glob("*.yaml")))
            elif p.is_file():
                out.append(cases_mod.Case.load(p))
    return out


def _resolve_by_slug(slugs: Sequence[str],
                    roots: Sequence[str] = (".", "cases")) -> dict[str, "cases_mod.Case"]:
    """Find case files whose filename or `slug:` field matches one of `slugs`."""
    wanted = set(slugs)
    out: dict[str, cases_mod.Case] = {}
    for root in roots:
        base = Path(root)
        if not base.is_dir():
            continue
        for path in sorted(base.glob("*.yaml")):
            stem = path.stem
            if stem in wanted and stem not in out:
                out[stem] = cases_mod.Case.load(path)
                continue
            # Filenames drift (drafted cases get suffixes); the slug is authoritative.
            try:
                case = cases_mod.Case.load(path)
            except Exception:
                continue
            if case.slug in wanted and case.slug not in out:
                out[case.slug] = case
        if len(out) == len(wanted):
            break
    return out


def _judge_for(args: argparse.Namespace) -> Judge | None:
    if getattr(args, "no_judge", False):
        return None
    spec = getattr(args, "judge", None)
    if spec:
        harness, _, model = spec.partition(":")
        return Judge(harness=harness or "claude", model=model or "claude-haiku-5-5")
    return Judge.from_env()


def cmd_run(args: argparse.Namespace) -> int:
    con = report.console(stderr=bool(args.json))
    case_list = _load_cases(args.case)
    if not case_list:
        print(f"no cases matched {args.case!r}", file=sys.stderr)
        return 1
    target_list = [targets.Target.parse(t.strip()) for t in args.target.split(",")]
    judge = _judge_for(args)
    trace_dir = Path(args.traces).expanduser() if args.traces else Path("traces")
    aggregates, details = _execute(case_list, target_list, args.reps, judge, trace_dir, args)
    if args.json:
        print(report.dump_json({"aggregates": aggregates, "details": details}))
    else:
        con.print(report.bench_table(aggregates))
        if len(case_list) > 1:
            con.print(report.matrix_table(aggregates))
    if args.report:
        path = Path(args.report).expanduser()
        path.write_text(report.bench_markdown(aggregates, details), encoding="utf-8")
        con.print(f"report: {path}")
    failed = sum(1 for d in details if d["failed_checks"])
    return 0 if failed == 0 else 2


def cmd_bench(args: argparse.Namespace) -> int:
    # With --json, stdout carries the payload and nothing else.
    con = report.console(stderr=bool(args.json))
    case_list = _load_cases(args.cases)
    if not case_list:
        print(f"no cases matched {args.cases!r}", file=sys.stderr)
        return 1
    target_list = [targets.Target.parse(t.strip()) for t in args.targets.split(",")]
    judge = _judge_for(args)
    trace_dir = Path(args.traces).expanduser() if args.traces else Path("traces")
    aggregates, details = _execute(case_list, target_list, args.reps, judge, trace_dir, args)
    if args.json:
        print(report.dump_json({"aggregates": aggregates, "details": details}))
    con.print(report.matrix_table(aggregates))
    con.print(report.bench_table(aggregates))
    # Cost view: what the same eval suite costs per model.
    t = report.Table(title="cost per full suite pass", expand=True)
    t.add_column("target")
    t.add_column("pass rate", justify="right")
    t.add_column("mean cost/run", justify="right")
    t.add_column("cost per pass", justify="right")
    t.add_column("mean tokens", justify="right")
    for target in sorted({a["target"] for a in aggregates}):
        rows = [a for a in aggregates if a["target"] == target]
        rate = statistics.fmean(a["pass_rate"] for a in rows)
        cost = sum(a["cost_per_run"] for a in rows)
        per_pass = cost / rate if rate else float("inf")
        toks = statistics.fmean((a["input_tokens"] + a["output_tokens"]) / max(a["runs"], 1) for a in rows)
        t.add_row(target, f"{rate * 100:.0f}%", f"${cost:.4f}",
                  f"${per_pass:.4f}" if rate else "∞", _num(toks))
    con.print(t)
    if args.out:
        path = Path(args.out).expanduser()
        path.write_text(report.bench_markdown(aggregates, details), encoding="utf-8")
        con.print(f"report: {path}")
    if args.baseline or args.baseline_out:
        baseline = gate.Baseline.from_aggregates(args.baseline or "default", aggregates)
        if args.baseline:
            with _store(args) as st:
                st.save_baseline(args.baseline, baseline.as_dict())
            con.print(f"baseline saved: [bold]{args.baseline}[/bold]")
        if args.baseline_out:
            path = baseline.write(Path(args.baseline_out).expanduser())
            con.print(f"baseline written: {path}")
    if args.gate:
        with _store(args) as st:
            baseline = _load_baseline(st, args.gate)
        report_obj = gate.compare(baseline, aggregates, _tolerances(args))
        con.print(report.gate_table(report_obj, width=con.width or 0))
        if not report_obj.ok:
            con.print(f"[bold red]gate failed[/bold red] · "
                      f"{len(report_obj.failures)} regression(s) vs {baseline.name}")
            return 1
    return 0


def _execute(case_list: Sequence[cases_mod.Case], target_list: Sequence[targets.Target], reps: int,
             judge: Judge | None, trace_dir: Path, args: argparse.Namespace
             ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    # Under --json nothing but JSON may reach stdout, so progress goes to stderr.
    con = report.console(stderr=bool(getattr(args, "json", False)))
    details: list[dict[str, Any]] = []
    run_ids: list[int] = []
    batch = store_mod.now() + f"-{os.getpid()}"
    with _store(args) as st:
        for case in case_list:
            for target in target_list:
                for rep in range(1, reps + 1):
                    con.print(f"[dim]run[/dim] {case.slug} · {target.label} · rep {rep}")
                    result = targets.run_case(case, target, trace_dir)
                    cost = result.cost
                    if cost is None:
                        cost = pricing.estimate([target.model], result.session.usage)
                    verdict = checks.run_checks(
                        case.checks, result.session.events, judge=judge,
                        cost_usd=cost, duration_ms=result.duration_ms,
                        workspace=str(result.workspace),
                        run_error=result.error or (
                            f"exit {result.exit_code}" if result.exit_code not in (0, None) else ""),
                    )
                    # Serialised once, from the verdict, so the JSON detail and the
                    # stored `checks` column cannot drift apart.
                    checks_json = verdict.as_list()
                    failed = [r for r in checks_json if not r["passed"]]
                    usage = result.session.usage
                    run_ids.append(st.record_run(
                        batch=batch,
                        case_slug=case.slug, target=target.harness, model=target.model, rep=rep,
                        passed=1 if verdict.passed else 0, score=verdict.score,
                        checks=json.dumps(checks_json, ensure_ascii=False),
                        cost=cost, input_tokens=usage.input, output_tokens=usage.output,
                        cache_read=usage.cache_read, duration_ms=result.duration_ms,
                        n_tool_calls=len([e for e in result.session.events if e.kind == "tool_call"]),
                        status="ok" if result.exit_code == 0 else f"exit {result.exit_code}",
                        error=result.error or None, trace_path=str(result.stdout_path),
                    ))
                    details.append({
                        "case": case.slug,
                        "target": target.label,
                        "rep": rep,
                        "passed": verdict.passed,
                        "score": verdict.score,
                        "checks": checks_json,
                        "failed_checks": failed,
                        "cost": cost,
                        "duration_ms": result.duration_ms,
                        "exit_code": result.exit_code,
                        "error": result.error,
                        "trace": str(result.stdout_path),
                    })
                    if not args.keep_workspace:
                        shutil.rmtree(result.workspace, ignore_errors=True)
        aggregates = report.aggregate_runs(st.runs(ids=run_ids))
    wanted = {c.slug for c in case_list}
    return [a for a in aggregates if a["case"] in wanted], details


def _tolerances(args: argparse.Namespace) -> gate.Tolerances:
    return gate.Tolerances(
        max_pass_drop=args.max_pass_drop,
        max_score_drop=args.max_score_drop,
        max_cost_rise=args.max_cost_rise,
        min_pass_rate=args.min_pass_rate,
        ignore_cost=args.ignore_cost,
        max_check_drop=getattr(args, "max_check_drop", 0.0),
        fail_on_check_drop=not getattr(args, "observe_checks", False),
    )


def _load_baseline(st: store_mod.Store, spec: str) -> gate.Baseline:
    """A baseline is either a JSON file or a name stored in the index."""
    path = Path(spec).expanduser()
    if path.is_file():
        return gate.Baseline.load(path)
    payload = st.load_baseline(spec)
    if payload is None:
        names = [r["name"] for r in st.baseline_names()]
        hint = f"; known: {', '.join(names)}" if names else "; none saved yet"
        raise SystemExit(f"no baseline {spec!r} (not a file, not in the DB){hint}")
    return gate.Baseline.load_payload(payload, name=spec)


def _targets_from_baseline(baseline: gate.Baseline) -> str:
    seen: list[str] = []
    for entry in baseline.entries.values():
        if entry.target not in seen:
            seen.append(entry.target)
    return ",".join(seen)


def cmd_gate(args: argparse.Namespace) -> int:
    con = report.console(stderr=bool(args.json))
    tolerances = _tolerances(args)
    with _store(args) as st:
        baseline = _load_baseline(st, args.baseline)
        # Default to the same targets the baseline was measured on.
        specs = args.targets or _targets_from_baseline(baseline)
        if not specs:
            print("baseline names no targets; pass --targets", file=sys.stderr)
            return 2
        target_list = [targets.Target.parse(t.strip()) for t in specs.split(",")]
        if args.cases:
            case_list = _load_cases(args.cases)
        else:
            # Rebuild the suite from the baseline itself: match each slug to a case
            # file (by filename or by the `slug:` inside), so a gate needs no --cases
            # and cannot silently run a different set than the baseline measured.
            wanted = sorted({e.case for e in baseline.entries.values()})
            found = _resolve_by_slug(wanted)
            missing = [slug for slug in wanted if slug not in found]
            if missing:
                print(f"cannot find case files for {missing}; pass --cases", file=sys.stderr)
                return 2
            case_list = [found[slug] for slug in wanted]
        if not case_list:
            print(f"no cases matched {cases_arg!r}", file=sys.stderr)
            return 1
        judge = _judge_for(args)
        trace_dir = Path(args.traces).expanduser() if args.traces else Path("traces")
        aggregates, details = _execute(case_list, target_list, args.reps, judge, trace_dir, args)
        if args.save_baseline:
            updated = gate.Baseline.from_aggregates(args.save_baseline, aggregates)
            st.save_baseline(args.save_baseline, updated.as_dict())
            con.print(f"baseline updated: [bold]{args.save_baseline}[/bold]")
            return 0
        result = gate.compare(baseline, aggregates, tolerances)

    if args.json:
        print(report.dump_json(result.as_dict()))
    con.print(report.gate_table(result, width=con.width or 0))
    if args.report:
        path = Path(args.report).expanduser()
        path.write_text(report.gate_markdown(result), encoding="utf-8")
        con.print(f"report: {path}")
    if result.failures:
        con.print(f"[bold red]gate failed[/bold red] · {len(result.failures)} regression(s) "
                  f"vs [bold]{baseline.name}[/bold]")
        return 1
    con.print(f"[green]gate passed[/green] · no regression vs {baseline.name}")
    return 0


def cmd_baselines(args: argparse.Namespace) -> int:
    con = report.console(stderr=bool(args.json))
    with _store(args) as st:
        if args.remove:
            removed = st.delete_baseline(args.remove)
            print(f"removed {args.remove!r}" if removed else f"no baseline {args.remove!r}")
            return 0 if removed else 1
        rows = st.baseline_names()
    if args.json:
        print(report.dump_json([dict(r) for r in rows]))
        return 0
    if not rows:
        print("no baselines saved (byoe bench --baseline NAME)")
        return 0
    t = report.Table(title="saved baselines")
    t.add_column("name")
    t.add_column("created")
    for r in rows:
        t.add_row(r["name"], r["created_at"])
    con.print(t)
    return 0


# ---------------------------------------------------------------------- cost
def cmd_cost(args: argparse.Namespace) -> int:
    con = report.console(stderr=bool(args.json))
    with _store(args) as st:
        rows = st.cost_rollup(args.group_by)
    if args.json:
        print(report.dump_json([dict(r) for r in rows]))
        return 0
    # Not expand=True: rich then shrinks every column evenly, truncating the
    # numbers this table exists to show.
    t = report.Table(title=f"cost by {args.group_by}")
    # Rich shrinks evenly, which truncates an ISO date; give the bucket its width.
    bucket_w = {"project": 30, "model": 28, "harness": 10, "day": 12, "session": 36}[args.group_by]
    t.add_column("bucket", justify="left", max_width=bucket_w, no_wrap=True)
    for col in ("sess", "turns", "output", "cache", "cost", "$/sess"):
        t.add_column(col, justify="right", no_wrap=True)
    for r in rows[: args.limit]:
        cost = float(r["cost_usd"] or 0)
        t.add_row(_short_bucket(args.group_by, r["bucket"]), str(r["sessions"]), _num(r["turns"]),
                  _num(r["output_tokens"]), _num(r["cache_read"]),
                  report.money_short(cost), report.money_short(cost / max(r['sessions'], 1)))
    con.print(t)
    return 0


def _short_bucket(group_by: str, bucket: str | None) -> str:
    """Absolute paths are unreadable in a table; the tail identifies a project."""
    if not bucket:
        return "?"
    if group_by == "project" and bucket.startswith("/"):
        parts = bucket.strip("/").split("/")
        return "/".join(parts[-2:]) if len(parts) > 1 else parts[0]
    return bucket


def cmd_mcp(args: argparse.Namespace) -> int:
    """Serve MCP on stdio. Nothing may print to stdout except protocol frames."""
    from . import mcp

    if args.db:
        import os

        os.environ["BYOE_DB"] = args.db
    return mcp.serve()


def cmd_search(args: argparse.Namespace) -> int:
    con = report.console(stderr=bool(args.json))
    with _store(args) as st:
        rows = st.search(args.query, args.limit)
    if args.json:
        print(report.dump_json([dict(r) for r in rows]))
        return 0
    for r in rows:
        con.print(f"[dim]{r['session_id'][:8]} #{r['seq']} {r['role']}/{r['kind']} "
                  f"{r['tool'] or ''}[/dim] {r['snip']}")
    if not rows:
        print("no matches")
    return 0


# ----------------------------------------------------------------------- cli
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="byoe", description="Bring Your Own Evals")
    p.add_argument("--db", help="index database (default ~/.byoe/byoe.db)")
    sub = p.add_subparsers(dest="command", required=True)

    idx = sub.add_parser("index", help="parse session files into the index")
    idx.add_argument("--harness", help="comma list: claude,omp")
    idx.add_argument("--roots", nargs="*", help="extra files/dirs of session jsonl")
    idx.add_argument("--force", action="store_true", help="re-parse unchanged files")
    idx.add_argument("--include-live", action="store_true",
                     help="also index sessions that are still being written (not recommended)")
    idx.add_argument("--live-window", type=int, default=120,
                     help="a session file changed this many seconds ago counts as live (default 120)")
    idx.add_argument("--verbose", action="store_true")
    idx.add_argument("--progress", action="store_true")
    idx.set_defaults(func=cmd_index)

    st = sub.add_parser("stats", help="corpus totals")
    st.set_defaults(func=cmd_stats)

    sg = sub.add_parser("signals", help="list detectors and their hit counts")
    sg.add_argument("--project")
    sg.set_defaults(func=cmd_signals)

    fd = sub.add_parser("findings", help="list findings")
    fd.add_argument("--signal", help="comma list of signals")
    fd.add_argument("--min-severity", type=int, default=0, choices=[0, 1, 2, 3])
    fd.add_argument("--project")
    fd.add_argument("--since", help="ISO date, e.g. 2026-01-01")
    fd.add_argument("--limit", type=int, default=50)
    fd.add_argument("--json", action="store_true")
    fd.set_defaults(func=cmd_findings)

    sh = sub.add_parser("show", help="show one finding with evidence")
    sh.add_argument("finding_id", help="finding id or stable key")
    sh.set_defaults(func=cmd_show)

    dr = sub.add_parser("draft", help="turn findings into case YAML")
    dr.add_argument("--from", dest="from_", help="finding id or stable key")
    dr.add_argument("--signal", help="comma list of signals to draft")
    dr.add_argument("--min-severity", type=int, default=2, choices=[1, 2, 3])
    dr.add_argument("--project")
    dr.add_argument("--limit", type=int, default=10)
    dr.add_argument("--out", default="cases")
    dr.add_argument("--refine", action="store_true",
                    help="have a model rewrite prompt/rubric into a standalone case")
    dr.add_argument("--judge", help="judge target for --refine, e.g. claude:claude-haiku-5-5")
    dr.set_defaults(func=cmd_draft)

    cs = sub.add_parser("cases", help="list registered cases")
    cs.set_defaults(func=cmd_cases)

    for name, fn in (("run", cmd_run), ("bench", cmd_bench)):
        sp = sub.add_parser(name, help="execute cases against targets")
        if name == "run":
            sp.add_argument("--case", required=True, help="path/glob/dir of case YAML")
            sp.add_argument("--target", required=True, help="claude:model,omp:model (comma list)")
        else:
            sp.add_argument("--cases", required=True, help="path/glob/dir of case YAML")
            sp.add_argument("--targets", required=True, help="comma list of harness:model")
        sp.add_argument("--reps", type=int, default=1, help="repetitions per case (non-determinism)")
        sp.add_argument("--judge", help="judge target, e.g. claude:claude-haiku-5-5")
        sp.add_argument("--no-judge", action="store_true", help="skip llm_judge checks")
        sp.add_argument("--traces", help="dir for raw stream traces")
        sp.add_argument("--keep-workspace", action="store_true")
        sp.add_argument("--json", action="store_true")
        if name == "run":
            sp.add_argument("--report", help="write a markdown report")
        else:
            sp.add_argument("--out", help="write a markdown report")
            sp.add_argument("--baseline", help="save this run as a named baseline")
            sp.add_argument("--baseline-out", help="also write this run as a baseline JSON")
            sp.add_argument("--gate", help="compare against this baseline (name or JSON path)")
        sp.set_defaults(func=fn)

    # ---- gate
    g = sub.add_parser("gate", help="diff a run against a baseline, exit 1 on regression")
    g.add_argument("--baseline", required=True, help="baseline name (in DB) or JSON path")
    g.add_argument("--cases", help="cases to run (omit to reuse the baseline's own labels)")
    g.add_argument("--targets", help="comma list of harness:model (default: baseline's targets)")
    g.add_argument("--reps", type=int, default=1)
    g.add_argument("--judge", help="judge target, e.g. claude:claude-haiku-5-5")
    g.add_argument("--no-judge", action="store_true")
    g.add_argument("--traces")
    g.add_argument("--keep-workspace", action="store_true")
    g.add_argument("--max-pass-drop", type=float, default=0.05,
                   help="allowed absolute pass-rate drop (default 0.05)")
    g.add_argument("--max-score-drop", type=float, default=0.02)
    g.add_argument("--max-cost-rise", type=float, default=0.25,
                   help="allowed relative cost increase (default 0.25 = 25%%)")
    g.add_argument("--min-pass-rate", type=float, default=0.0,
                   help="absolute floor regardless of baseline")
    g.add_argument("--ignore-cost", action="store_true")
    g.add_argument("--max-check-drop", type=float, default=0.0,
                   help="allowed per-check pass-rate drop (default 0: any drop counts)")
    g.add_argument("--observe-checks", action="store_true",
                   help="report per-check regressions without failing the gate")
    g.add_argument("--json", action="store_true")
    g.add_argument("--report", help="write a markdown gate report")
    g.add_argument("--save-baseline", help="update the baseline with this run instead")
    g.set_defaults(func=cmd_gate)

    bl = sub.add_parser("baselines", help="list or remove saved baselines")
    bl.add_argument("--remove", help="delete this baseline")
    bl.add_argument("--json", action="store_true")
    bl.set_defaults(func=cmd_baselines)

    ct = sub.add_parser("cost", help="cost/token rollups from the corpus")
    ct.add_argument("--group-by", default="project",
                    choices=["project", "model", "harness", "day", "session"])
    ct.add_argument("--limit", type=int, default=25)
    ct.add_argument("--json", action="store_true")
    ct.set_defaults(func=cmd_cost)

    mc = sub.add_parser("mcp", help="serve the index and eval pipeline over MCP (stdio)")
    mc.set_defaults(func=cmd_mcp)

    se = sub.add_parser("search", help="full-text search across indexed events")
    se.add_argument("query")
    se.add_argument("--limit", type=int, default=20)
    se.add_argument("--json", action="store_true")
    se.set_defaults(func=cmd_search)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
