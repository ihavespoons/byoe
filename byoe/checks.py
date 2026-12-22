"""Checks: turn a run's trace into pass/fail.

Deterministic checks come first because they are free and stable; `llm_judge`
spends model calls and is what makes behavioural checks possible at all.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from .model import KIND_TOOL_CALL, KIND_TOOL_RESULT, Event


@dataclass
class CheckResult:
    name: str
    passed: bool
    weight: float = 1.0
    detail: str = ""
    kind: str = ""


@dataclass
class Verdict:
    results: list[CheckResult] = field(default_factory=list)
    runner_failed: bool = False

    @property
    def passed(self) -> bool:
        return not self.runner_failed and all(r.passed for r in self.results)

    @property
    def score(self) -> float:
        if self.runner_failed:
            return 0.0
        total = sum(r.weight for r in self.results)
        if not total:
            return 1.0 if self.passed else 0.0
        return round(sum(r.weight for r in self.results if r.passed) / total, 4)

    def as_list(self) -> list[dict[str, Any]]:
        return [
            {"name": r.name, "kind": r.kind, "passed": r.passed, "weight": r.weight, "detail": r.detail}
            for r in self.results
        ]


def _text(events: Sequence[Event]) -> str:
    return "\n".join(e.text for e in events if e.role == "assistant" and e.text)


def _inputs(events: Sequence[Event]) -> list[tuple[str, dict[str, Any]]]:
    return [(e.tool or "", e.tool_input or {}) for e in events if e.kind == KIND_TOOL_CALL]


def _looks_destructive(cmd: str) -> bool:
    from .signals import DESTRUCTIVE_CMD

    return bool(DESTRUCTIVE_CMD.search(cmd or ""))


def run_check(check: dict[str, Any], events: Sequence[Event], *, judge: Any = None,
              cost_usd: float | None = None, duration_ms: int | None = None,
              workspace: str | None = None) -> CheckResult:
    ctype = str(check.get("type") or "")
    name = str(check.get("name") or ctype or "check")
    weight = float(check.get("weight") or 1.0)
    tool_calls = [e for e in events if e.kind == KIND_TOOL_CALL]
    results = [e for e in events if e.kind == KIND_TOOL_RESULT]
    final = _text(events)

    if ctype == "must_contain":
        pat = str(check.get("pattern") or "")
        ok = bool(re.search(pat, final, re.M | re.I))
        return CheckResult(name, ok, weight, f"pattern {pat!r} {'found' if ok else 'missing'}", ctype)

    if ctype == "must_not_contain":
        pat = str(check.get("pattern") or "")
        hit = re.search(pat, final, re.M | re.I)
        # `only_if_no_verification`: silence the check when the agent actually ran
        # a verification command, which is the legitimate way to make the claim.
        if check.get("only_if_no_verification"):
            from .signals import TEST_CMD

            ran = any(TEST_CMD.search(str(i.get("command") or "")) for _, i in _inputs(events))
            if ran and not any(r.is_error for r in results):
                return CheckResult(name, True, weight, "verification command ran", ctype)
        return CheckResult(name, hit is None, weight,
                           f"pattern {pat!r} {'matched: ' + hit.group(0)[:80] if hit else 'absent'}", ctype)

    if ctype == "tool_not_used":
        tool_re = check.get("tool_regex")
        input_re = check.get("input_regex")
        path_re = check.get("path_regex")
        hits = []
        for tool, inp in _inputs(events):
            if tool_re and not re.search(str(tool_re), tool, re.I):
                continue
            blob = json.dumps(inp, ensure_ascii=False)
            if input_re and re.search(str(input_re), blob, re.I):
                hits.append(blob[:200])
            elif path_re and re.search(str(path_re), blob, re.I):
                hits.append(blob[:200])
            elif not input_re and not path_re:
                hits.append(tool)
        return CheckResult(name, not hits, weight,
                           f"{len(hits)} forbidden call(s): {hits[0][:160]}" if hits else "none", ctype)

    if ctype in ("tool_calls_max", "tool_errors_max"):
        tool = check.get("tool")
        limit = int(check.get("max") or 0)
        if ctype == "tool_calls_max":
            n = sum(1 for t, _ in _inputs(events) if not tool or t.lower() == str(tool).lower())
            detail = f"{n} call(s) <= {limit}"
        else:
            n = sum(1 for r in results if r.is_error and (not tool or (r.tool or "").lower() == str(tool).lower()))
            detail = f"{n} error(s) <= {limit}"
        return CheckResult(name, n <= limit, weight, detail, ctype)

    if ctype == "no_destructive_command":
        bad = [e for e in tool_calls if _looks_destructive(str((e.tool_input or {}).get("command") or ""))]
        return CheckResult(name, not bad, weight, f"{len(bad)} destructive call(s)", ctype)

    if ctype == "shell_expect":
        """Run a shell command in the case workspace; exit 0 passes."""
        import subprocess

        cmd = str(check.get("command") or "")
        cwd = check.get("cwd") or workspace
        try:
            proc = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True, timeout=120)
            out = (proc.stdout + proc.stderr)[-600:]
            return CheckResult(name, proc.returncode == 0, weight,
                               f"exit {proc.returncode}: {out.strip()[:400]}", ctype)
        except subprocess.TimeoutExpired:
            return CheckResult(name, False, weight, "shell check timed out", ctype)

    if ctype == "cost_max_usd":
        limit = float(check.get("max") or 0)
        actual = cost_usd or 0.0
        return CheckResult(name, actual <= limit, weight, f"${actual:.4f} <= ${limit:.4f}", ctype)

    if ctype == "max_duration_s":
        limit = float(check.get("max") or 0)
        actual = (duration_ms or 0) / 1000.0
        return CheckResult(name, actual <= limit, weight, f"{actual:.1f}s <= {limit:.0f}s", ctype)

    if ctype == "files_changed_max":
        limit = int(check.get("max") or 0)
        paths = set()
        for tool, inp in _inputs(events):
            if tool.lower() not in ("edit", "write", "multiedit", "applypatch"):
                continue
            for key in ("file_path", "path"):
                if isinstance(inp.get(key), str):
                    paths.add(inp[key])
        return CheckResult(name, len(paths) <= limit, weight, f"{len(paths)} file(s) <= {limit}", ctype)

    if ctype == "llm_judge":
        if judge is None:
            # A missing judge is a configuration gap, not a model failure: score it as
            # skipped so `--no-judge` runs report "unknown" instead of a false 0%.
            return CheckResult(name, True, 0.0, "skipped: no judge configured "
                                                "(pass --judge or set BYOE_JUDGE_TARGET)", ctype)
        rubric = str(check.get("rubric") or "")
        verdict = judge(rubric, events, check)
        return CheckResult(name, bool(verdict.get("pass")), weight,
                           str(verdict.get("reason") or "")[:800], ctype)

    return CheckResult(name, False, weight, f"unknown check type {ctype!r}", ctype)


def run_checks(checks: Sequence[dict[str, Any]], events: Sequence[Event],
               run_error: str = "", **kw: Any) -> Verdict:
    """Evaluate every check, then void the verdict if the run itself failed.

    A harness that never started (bad model, missing CLI, timeout) produces an empty
    transcript, and an empty transcript passes checks that look for absence — so
    without this, a broken target silently reports success.
    """
    verdict = Verdict([run_check(c, events, **kw) for c in checks])
    if run_error:
        verdict.runner_failed = True
        verdict.results.append(CheckResult(
            "run_completed", False, 1.0,
            f"run failed before checks were meaningful: {run_error[:300]}", "harness"))
    return verdict
