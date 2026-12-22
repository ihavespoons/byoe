"""Rendering: terminal tables and a self-contained Markdown/HTML report."""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from typing import Any, Iterable, Sequence

from rich.console import Console
from rich.table import Table
from rich.text import Text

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
    from .store import merge_checks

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
            # Per-check rates travel with the aggregate so a saved baseline
            # remembers which rubric line was healthy, not just the case score.
            "checks": merge_checks(r["checks"] for r in group),
            "input_tokens": sum(int(r["input_tokens"] or 0) for r in group),
            "output_tokens": sum(int(r["output_tokens"] or 0) for r in group),
        })
    return out


VERDICT_STYLE = {
    "regressed": ("✗ regressed", "bold red"),
    "improved": ("↑ improved", "green"),
    "new": ("+ new", "cyan"),
    "missing": ("? missing", "yellow"),
    "ok": ("= ok", "dim"),
}


def gate_table(report: Any, width: int = 0) -> Table:
    sub = getattr(report, "baseline", None)
    t = Table(title=f"byoe gate · baseline {getattr(sub, 'name', '?')}", expand=True)
    # Numeric pairs are the payload and never shrink; the free-text columns are
    # dropped from the right when the terminal is narrow (`--json`/markdown for full).
    narrow = 0 < width < 110
    cols = [("verdict", {"width": 12, "no_wrap": True}),
            ("target", {"ratio": 2, "no_wrap": True, "overflow": "ellipsis"}),
            ("case", {"ratio": 2, "no_wrap": True, "overflow": "ellipsis"}),
            ("pass", {"justify": "right", "width": 14, "no_wrap": True}),
            ("score", {"justify": "right", "width": 14, "no_wrap": True}),
            ("cost/run", {"justify": "right", "width": 19, "no_wrap": True})]
    if not narrow:
        cols.append(("failing checks", {"ratio": 3, "overflow": "ellipsis"}))
    for col, kw in cols:
        t.add_column(col, **kw)
    for d in report.deltas:
        label, style = VERDICT_STYLE.get(d.verdict, (d.verdict, ""))
        before, after = d.before, d.after

        def pair(attr: str, fmt: str) -> str:
            b = getattr(before, attr) if before else None
            a = getattr(after, attr) if after else None
            if b is None:
                return f"— → {fmt.format(a)}"
            if a is None:
                return f"{fmt.format(b)} → —"
            return f"{fmt.format(b)} → {fmt.format(a)}"

        row = [label, d.target, d.case,
               pair("pass_rate", "{:.0%}"),
               pair("score", "{:.2f}"),
               pair("cost_per_run", "${:.4f}")]
        if not narrow:
            broken = [c for c in d.checks if c.verdict in ("regressed", "missing")]
            if broken:
                lines = [f"{c.name} {c.before_rate:.0%}→{c.after_rate:.0%}"
                         for c in broken]
                row.append(Text(", ".join(lines), style="red"))
            else:
                row.append(Text("; ".join(d.reasons) or "within tolerance", style=style))
        t.add_row(*row)
    return t


def gate_markdown(report: Any) -> str:
    lines = [f"# BYOE gate · baseline `{report.baseline.name}`", ""]
    status = "PASS" if report.ok else "FAIL"
    counts = ", ".join(f"{n} {k}" for k, n in sorted(report.counts().items()))
    lines += [f"**{status}** — {counts}", ""]
    if not report.deltas:
        return "\n".join(lines + ["No comparable runs."])
    lines += ["| verdict | target | case | pass | score | cost/run | note |",
              "|---|---|---|---:|---:|---:|---|"]
    for d in report.deltas:
        b, a = d.before, d.after
        pr = f"{b.pass_rate:.0%} → {a.pass_rate:.0%}" if b and a else (
            f"— → {a.pass_rate:.0%}" if a else f"{b.pass_rate:.0%} → —")
        sc = f"{b.score:.2f} → {a.score:.2f}" if b and a else (
            f"— → {a.score:.2f}" if a else f"{b.score:.2f} → —")
        co = f"${b.cost_per_run:.4f} → ${a.cost_per_run:.4f}" if b and a else (
            f"— → ${a.cost_per_run:.4f}" if a else f"${b.cost_per_run:.4f} → —")
        note = "; ".join(d.reasons) or "within tolerance"
        lines.append(f"| {d.verdict} | `{d.target}` | `{d.case}` | {pr} | {sc} | {co} | {clean(note)} |")

    broken = [d for d in report.deltas if d.failed_checks]
    if broken:
        lines += ["", "## Failing checks", "",
                  "| target | case | check | kind | before | after | detail |",
                  "|---|---|---|---|---:|---:|---|"]
        for d in broken:
            for c in d.failed_checks:
                before = "—" if c.before_rate is None else f"{c.before_rate:.0%}"
                after = "—" if c.after_rate is None else f"{c.after_rate:.0%}"
                lines.append(f"| `{d.target}` | `{d.case}` | `{c.name}` | {c.kind} | "
                             f"{before} | {after} | {clean(c.detail)} |")
    return "\n".join(lines)


def clean(text: str) -> str:
    """Markdown table cells cannot contain a raw pipe or newline."""
    return (text or "").replace("|", "\\|").replace("\n", " ").strip()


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
