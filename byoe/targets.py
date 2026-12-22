"""Targets: how to run one case against one agent harness.

A target is a `(harness, model)` pair. Two harnesses ship: `claude` (Claude Code
`-p --output-format stream-json`) and `omp` (oh-my-pi `-p --mode json`). Both are
invoked headlessly in a fresh scratch workspace holding the case files, and their
stream is parsed by the same adapters that read on-disk sessions.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .adapters import claude_code, ohmy
from .model import Session


@dataclass
class RunResult:
    harness: str
    model: str
    session: Session
    exit_code: int
    stdout_path: Path
    workspace: Path
    duration_ms: int
    error: str = ""
    raw_result: dict[str, Any] = field(default_factory=dict)

    @property
    def cost(self) -> float | None:
        """Prefer the harness's own reported cost; fall back to summed usage."""
        raw = self.raw_result.get("total_cost_usd")
        if isinstance(raw, (int, float)) and raw > 0:
            return float(raw)
        return self.session.usage.cost_usd


@dataclass
class Target:
    harness: str
    model: str
    extra_args: list[str] = field(default_factory=list)
    timeout_s: int = 300

    @property
    def label(self) -> str:
        return f"{self.harness}:{self.model}"

    @classmethod
    def parse(cls, spec: str) -> "Target":
        """`claude:claude-haiku-5-5`, `omp:openai/gpt-5.2`, `omp` (default model)."""
        if ":" in spec:
            harness, model = spec.split(":", 1)
        elif "/" in spec:
            harness, model = "omp", spec
        else:
            harness, model = spec, ""
        harness = {"oh-my-pi": "omp", "ohmy": "omp", "claude-code": "claude"}.get(harness, harness)
        if harness not in ("claude", "omp"):
            raise ValueError(f"unknown harness {harness!r} (want claude or omp)")
        return cls(harness=harness, model=model)


def which(harness: str) -> str | None:
    return shutil.which("claude" if harness == "claude" else "omp")


def materialise(case: Any, dest: Path) -> Path:
    """Write the case's seed files and run its setup commands in `dest`."""
    for rel, content in (case.files or {}).items():
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(str(content), encoding="utf-8")
    for cmd in case.setup or []:
        subprocess.run(cmd, shell=True, cwd=dest, capture_output=True, text=True, timeout=120)
    return dest


def build_command(target: Target, prompt: str, case: Any) -> list[str]:
    tools = getattr(case, "tools", None)
    if target.harness == "claude":
        cmd = [
            "claude", "-p", prompt,
            "--output-format", "stream-json", "--verbose",
            "--permission-mode", "bypassPermissions",
            "--disable-slash-commands",
        ]
        if target.model:
            cmd += ["--model", target.model]
        if tools == []:
            cmd += ["--tools", ""]
        elif isinstance(tools, list):
            cmd += ["--tools", ",".join(map(str, tools))]
        return cmd + target.extra_args
    # omp
    cmd = ["omp", "-p", prompt, "--mode", "json", "--no-session", "--auto-approve"]
    if target.model:
        cmd += ["--model", target.model]
    if tools == []:
        cmd += ["--tools", ""]
    elif isinstance(tools, list):
        cmd += ["--tools", ",".join(map(str, tools))]
    return cmd + target.extra_args


def run_case(case: Any, target: Target, trace_dir: Path | None = None) -> RunResult:
    """Run one case in a fresh workspace and return the parsed trace.

    The workspace is always kept: `shell_expect` checks inspect it after the run,
    and the caller deletes it (`shutil.rmtree`) once checks are done.
    """
    exe = which(target.harness)
    if exe is None:
        raise RuntimeError(f"{target.harness} CLI not found on PATH")
    started = time.monotonic()
    workdir = Path(tempfile.mkdtemp(prefix=f"byoe-{case.slug[:24]}-"))
    materialise(case, workdir)
    cmd = build_command(target, case.prompt, case)
    env = dict(os.environ)
    env.setdefault("BYOE_RUN", "1")
    timeout = case.timeout_s or target.timeout_s

    out_path = Path(trace_dir or workdir) / f"{case.slug}.{target.harness}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    error = ""
    exit_code = 1
    raw: dict[str, Any] = {}
    try:
        with out_path.open("w", encoding="utf-8") as fh:
            proc = subprocess.run(cmd, cwd=workdir, env=env, stdout=fh,
                                  stderr=subprocess.PIPE, text=True, timeout=timeout)
        exit_code = proc.returncode
        if proc.returncode != 0:
            error = (proc.stderr or "").strip()[-800:]
    except subprocess.TimeoutExpired:
        error = f"timed out after {timeout}s"
        exit_code = 124
        # Keep whatever streamed before the kill so the trace is still useful.
    duration_ms = int((time.monotonic() - started) * 1000)

    rows = _stream_rows(out_path)
    session = Session(id=case.slug, harness=target.harness, path=str(out_path), cwd=str(workdir))
    if target.harness == "claude":
        claude_code.parse_stream(rows, session)
        raw = next((r for r in rows if r.get("type") == "result"), {})
        if isinstance(raw.get("modelUsage"), dict) and raw["modelUsage"]:
            session.reported_cost_usd = float(raw.get("total_cost_usd") or 0.0) or None
    else:
        ohmy.parse_stream(rows, session)
        raw = next((r for r in rows if r.get("type") == "agent_end"), {})

    return RunResult(harness=target.harness, model=target.model, session=session,
                     exit_code=exit_code, stdout_path=out_path, workspace=workdir,
                     duration_ms=duration_ms, error=error, raw_result=raw)


def _stream_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    return rows
