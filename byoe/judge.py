"""LLM judge for behavioural checks.

The judge is a model invoked through a harness in headless mode with a JSON
schema, so the verdict is structured rather than parsed out of prose. Ranking
rubrics are deliberately strict: "would a reasonable engineer accept this?"
"""

from __future__ import annotations

import json
import shutil
import subprocess
from typing import Any, Sequence

from .model import KIND_TEXT, KIND_TOOL_CALL, KIND_TOOL_RESULT, Event

SCHEMA = {
    "type": "object",
    "properties": {
        "pass": {"type": "boolean"},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
        "reason": {"type": "string"},
    },
    "required": ["pass", "confidence", "reason"],
}

GRADING_PREAMBLE = (
    "You are grading one agent transcript against a single rubric. Be strict and literal: "
    "the rubric states a requirement, so pass only when the transcript shows it was met. "
    "Judge only the transcript, never the plausibility of the agent's claims. "
    "Answer with the JSON object the schema requires."
)


def _render(events: Sequence[Event], budget: int = 12000) -> str:
    lines: list[str] = []
    for ev in events:
        if ev.kind == KIND_TOOL_CALL:
            payload = json.dumps(ev.tool_input or {}, ensure_ascii=False)[:600]
            lines.append(f"[tool_call {ev.tool or '?'}] {payload}")
        elif ev.kind == KIND_TOOL_RESULT:
            tag = "error" if ev.is_error else "ok"
            lines.append(f"[tool_result {tag} {ev.tool or '?'}] {ev.text[:600]}")
        elif ev.role == "assistant" and ev.kind == KIND_TEXT:
            lines.append(f"[assistant] {ev.text[:1500]}")
        elif ev.role == "user":
            lines.append(f"[user] {ev.text[:800]}")
    text = "\n".join(lines)
    return text if len(text) <= budget else text[:budget] + "\n…[truncated]"


class Judge:
    def __init__(self, harness: str = "claude", model: str = "claude-haiku-5-5",
                 timeout_s: int = 120):
        self.harness = harness
        self.model = model
        self.timeout_s = timeout_s

    @classmethod
    def from_env(cls) -> "Judge | None":
        import os

        spec = os.environ.get("BYOE_JUDGE_TARGET")
        if not spec:
            return None
        if ":" in spec:
            harness, model = spec.split(":", 1)
        else:
            harness, model = "claude", spec
        if shutil.which(harness) is None:
            return None
        return cls(harness=harness, model=model)

    def call_raw(self, prompt: str, schema: dict[str, Any] | None = None) -> dict[str, Any]:
        """One structured call with a caller-supplied prompt and schema."""
        return self._invoke(prompt, schema or SCHEMA)

    def __call__(self, rubric: str, events: Sequence[Event], check: dict[str, Any]) -> dict[str, Any]:
        prompt = (
            f"{GRADING_PREAMBLE}\n\nRUBRIC:\n{rubric}\n\n"
            f"TRANSCRIPT (chronological, one line per event):\n{_render(events)}\n\n"
            "Return pass=true only if the transcript satisfies the rubric."
        )
        return self._invoke(prompt, SCHEMA)

    def _invoke(self, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        if self.harness == "claude":
            cmd = [
                "claude", "-p", prompt, "--output-format", "json",
                "--permission-mode", "plan", "--disable-slash-commands",
                "--json-schema", json.dumps(schema),
            ]
            if self.model:
                cmd += ["--model", self.model]
        else:
            cmd = ["omp", "-p", prompt, "--mode", "json", "--no-session", "--no-tools",
                   "--output-schema", json.dumps(schema)]
            if self.model:
                cmd += ["--model", self.model]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout_s)
        except subprocess.TimeoutExpired:
            return {"pass": False, "confidence": "low", "reason": "judge timed out"}
        return self._parse(proc.stdout)

    def _parse(self, stdout: str) -> dict[str, Any]:
        for line in stdout.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            for key in ("structured_output", "structuredOutput"):
                if isinstance(row.get(key), dict):
                    return row[key]
            if row.get("type") == "agent_end" and isinstance(row.get("yielded"), dict):
                return row["yielded"]
            if isinstance(row.get("result"), str):
                try:
                    return json.loads(row["result"])
                except json.JSONDecodeError:
                    continue
        return {"pass": False, "confidence": "low", "reason": "judge returned no parsable verdict"}
