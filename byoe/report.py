"""Rendering: terminal tables and a self-contained Markdown/HTML report."""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from typing import Any, Iterable, Sequence

from rich.console import Console
from rich.table import Table

__all__ = ["Console", "Table", "console", "findings_table", "findings_markdown", "human",
           "bench_table", "matrix_table", "aggregate_runs", "write_report", "bench_markdown",
           "dump_json", "SEV_LABEL", "money", "money_short"]

SEV_LABEL = {1: "low", 2: "med", 3: "high"}


def console(stderr: bool = False) -> Console:
    """Shared console. `stderr=True` keeps machine-readable stdout clean."""
    return Console(stderr=stderr)


def findings_table(rows: Sequence[Any], limit: int = 50) -> Table:
    t = Table(title=f"byoe findings ({min(len(rows), limit)} shown, worst first)", show_lines=False,
              expand=True)
    # Fixed narrow columns, one flexible column: an 80-col terminal must still show
    # the signal and the start of the prompt. Ratios, not absolute widths, so rich
    # resolves them against the real terminal size.
    # Growth ratios only apply to the two columns whose length varies; the rest
    # carry fixed-width values and must not be squeezed.
    for col, kw in (
        ("key", {"no_wrap": True, "width": 13}),
        ("sev", {"no_wrap": True, "width": 5}),
        ("signal", {"no_wrap": True, "ratio": 1}),
        ("session", {"no_wrap": True, "width": 9}),
        ("turn", {"justify": "right", "no_wrap": True, "width": 4}),
        ("prompt / title", {"overflow": "ellipsis", "no_wrap": True, "ratio": 4}),
    ):
        t.add_column(col, **kw)
    for r in rows[:limit]:
        color = {3: "red", 2: "yellow", 1: "dim"}[int(r["severity"])]
        t.add_row(
            r["fkey"] or "",
            f"[{color}]{SEV_LABEL.get(int(r['severity']), '?')}[/{color}]",
            r["signal"],
            (r["session_id"] or "")[:8],
            str(r["turn"]),
            (r["prompt"] or r["title"] or "").replace("\n", " ")[:110],
        )
    return t


def findings_markdown(rows: Sequence[Any]) -> str:
    lines = ["| key | severity | signal | session | turn | prompt |", "|---|---|---|---|---:|---|"]
    for r in rows:
        prompt = (r["prompt"] or r["title"] or "").replace("\n", " ").replace("|", "\\|")[:120]
        lines.append(f"| `{r['fkey']}` | {SEV_LABEL.get(int(r['severity']), '?')} | {r['signal']} | "
                     f"`{(r['session_id'] or '')[:8]}` | {r['turn']} | {prompt} |")
    return "\n".join(lines)


def bench_table(rows: Sequence[dict[str, Any]]) -> Table:
    """rows: per (target, case) aggregated results."""
    t = Table(title="byoe bench", expand=True)
    for col in ("target", "case", "runs", "pass", "score", "cost/run", "p50 ms", "cache read"):
        t.add_column(col, justify="right" if col not in ("target", "case") else "left")
    for r in rows:
        rate = f"{r['pass_rate'] * 100:.0f}%"
        color = "green" if r["pass_rate"] == 1 else ("yellow" if r["pass_rate"] > 0.5 else "red")
        t.add_row(r["target"], r["case"], str(r["runs"]), f"[{color}]{rate}[/{color}]",
                  f"{r['score']:.2f}", f"${r['cost_per_run']:.4f}",
                  str(r["p50_ms"]), human(r["cache_read"] / max(r["runs"], 1)))
    return t


def matrix_table(rows: Sequence[dict[str, Any]]) -> Table:
    """Pass rate per target x case, the shape people actually read."""
    cases = sorted({r["case"] for r in rows})
    targets = sorted({r["target"] for r in rows})
    cells = {(r["target"], r["case"]): r for r in rows}
    t = Table(title="pass rate by target x case", expand=True)
    t.add_column("target", no_wrap=True)
    for c in cases:
        t.add_column(c[:22], justify="center")
    for target in targets:
        line = []
        for c in cases:
            r = cells.get((target, c))
            if not r:
                line.append("[dim]–[/dim]")
                continue
            pct = r["pass_rate"] * 100
            color = "green" if pct == 100 else ("yellow" if pct >= 50 else "red")
            line.append(f"[{color}]{pct:.0f}%[/{color}]")
        t.add_row(target, *line)
    return t


def money_short(value: float) -> str:
    """Compact money for narrow table cells: $3.05k, $1.2M."""
    for unit, scale in (("M", 1e6), ("k", 1e3)):
        if abs(value) >= scale:
            return f"${value / scale:.2f}{unit}"
    return f"${value:.2f}"


def money(value: float) -> str:
    """No unit on the row; keep the digits that matter for a comparison table."""
    return f"${value:,.0f}" if value >= 1000 else f"${value:.2f}"


def human(n: float) -> str:
    for unit in ("", "k", "M"):
        if abs(n) < 1000:
            return f"{n:.0f}{unit}"
        n /= 1000
    return f"{n:.1f}G"


def aggregate_runs(runs: Iterable[Any]) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, str], list[Any]] = defaultdict(list)
    for r in runs:
        target = f"{r['target']}:{r['model']}" if r["model"] else r["target"]
        buckets[(target, r["case_slug"])].append(r)
    out = []
    for (target, case), group in sorted(buckets.items()):
        ok = [r for r in group if r["passed"]]
        durations = sorted(int(r["duration_ms"] or 0) for r in group)
        out.append({
            "target": target,
            "case": case,
            "runs": len(group),
            "pass_rate": len(ok) / len(group),
            "score": statistics.fmean(float(r["score"] or 0) for r in group),
            "cost_per_run": statistics.fmean(float(r["cost"] or 0) for r in group),
            "p50_ms": durations[len(durations) // 2] if durations else 0,
            "cache_read": sum(int(r["cache_read"] or 0) for r in group),
            "input_tokens": sum(int(r["input_tokens"] or 0) for r in group),
            "output_tokens": sum(int(r["output_tokens"] or 0) for r in group),
        })
    return out


def write_report(path, *, aggregates: list[dict[str, Any]], details: list[dict[str, Any]],
                 findings: Sequence[Any] = ()) -> None:
    """Markdown report: readable in a PR, diffable across runs."""
    lines = ["# BYOE run report", ""]
    if aggregates:
        lines += ["## Scoreboard", "", "| target | case | runs | pass | mean score | cost/run | p50 ms |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for a in aggregates:
            lines.append(f"| `{a['target']}` | `{a['case']}` | {a['runs']} | "
                         f"{a['pass_rate'] * 100:.0f}% | {a['score']:.2f} | "
                         f"${a['cost_per_run']:.4f} | {a['p50_ms']} |")
        lines.append("")
    if details:
        lines += ["## Failures", ""]
        failed = [d for d in details if d.get("failed_checks")]
        if not failed:
            lines.append("None.")
        for d in failed[:60]:
            lines += [f"### `{d['case']}` on `{d['target']}` (rep {d['rep']})", ""]
            for c in d["failed_checks"]:
                lines.append(f"- **{c['name']}** ({c['kind']}) — {c['detail'][:400]}")
            lines.append("")
    if findings:
        lines += ["## Source findings", "", findings_markdown(findings), ""]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def dump_json(obj: Any) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False, default=str)


def bench_markdown(aggregates: list[dict[str, Any]], details: list[dict[str, Any]]) -> str:
    """Bench report: scoreboard, failure evidence, and the cost comparison."""
    lines = ["# BYOE bench", "", "| target | case | runs | pass | score | cost/run | p50 ms |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for a in aggregates:
        lines.append(f"| `{a['target']}` | `{a['case']}` | {a['runs']} | {a['pass_rate'] * 100:.0f}% | "
                     f"{a['score']:.2f} | ${a['cost_per_run']:.4f} | {a['p50_ms']} |")
    targets = sorted({a["target"] for a in aggregates})
    if targets:
        lines += ["", "| target | pass rate | mean cost/run | cost per pass |",
                  "|---|---:|---:|---:|"]
        for target in targets:
            rows = [a for a in aggregates if a["target"] == target]
            rate = statistics.fmean(a["pass_rate"] for a in rows)
            cost = sum(a["cost_per_run"] for a in rows)
            lines.append(f"| `{target}` | {rate * 100:.0f}% | ${cost:.4f} | "
                         f"{'$%.4f' % (cost / rate) if rate else '∞'} |")
    lines += ["", "## Failures", ""]
    failed = [d for d in details if d["failed_checks"]]
    if not failed:
        lines.append("None.")
    for d in failed:
        lines.append(f"### `{d['case']}` · `{d['target']}` · rep {d['rep']}")
        for c in d["failed_checks"]:
            lines.append(f"- **{c['name']}** ({c['kind']}) — {c['detail'][:500]}")
        if d.get("trace"):
            lines.append(f"- trace: `{d['trace']}`")
        lines.append("")
    return "\n".join(lines) + "\n"
