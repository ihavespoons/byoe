"""Refine a drafted case with a model.

A detector can only say "this turn went wrong". Turning it into a good eval needs
the prompt reworded so it stands alone (no session context, no dangling references)
and a rubric that states the requirement precisely. That is a model job, and it is
optional: without a judge target, drafts stay verbatim.
"""

from __future__ import annotations

import json
from typing import Any

from .judge import Judge
from .signals import Finding

SCHEMA = {
    "type": "object",
    "properties": {
        "prompt": {"type": "string"},
        "rubric": {"type": "string"},
        "expected": {"type": "string"},
        "setup": {"type": "string"},
    },
    "required": ["prompt", "rubric", "expected"],
}

INSTRUCTIONS = """\
You are converting a real agent failure into a self-contained evaluation case.

You get: the human prompt, the evidence of what the agent did, the signal that
fired, and what a correct outcome looks like.

Produce:
- `prompt`: the same task, rewritten so it stands alone. Remove references to
  earlier conversation, keep every explicit constraint the user stated, and keep
  the user's own wording where it carries intent. Do not reveal the failure.
- `rubric`: one paragraph stating exactly what a correct run must show, in terms
  observable in a transcript. Name the failure mode to avoid.
- `expected`: one or two sentences describing a correct run for a human reader.
- `setup`: optional shell commands that would prepare the workspace, or "".

Never invent files, credentials or repo state the evidence does not show.
"""


def refine(case: Any, finding: Finding | dict[str, Any], judge: Judge) -> Any:
    prompt = finding.prompt if isinstance(finding, Finding) else (finding["prompt"] or "")
    evidence = (finding.evidence if isinstance(finding, Finding)
                else json.loads(finding["evidence"] or "[]"))
    signal = finding.signal if isinstance(finding, Finding) else finding["signal"]
    titles = [e.get("text", "")[:400] for e in evidence[:6]]
    request = (
        f"{INSTRUCTIONS}\n\nSIGNAL: {signal}\n\nHUMAN PROMPT:\n{prompt}\n\n"
        f"EVIDENCE (chronological):\n" + "\n".join(f"- {t}" for t in titles) +
        f"\n\nCURRENT EXPECTATION:\n{case.expected_notes}\n\nCurrent rubric:\n"
        + "\n".join(str(c.get("rubric", "")) for c in case.checks if c.get("type") == "llm_judge")
    )
    out = judge.call_raw(request, SCHEMA)
    if not isinstance(out, dict) or not out.get("prompt"):
        return case
    case.prompt = str(out["prompt"]).strip() or case.prompt
    case.expected_notes = str(out.get("expected") or case.expected_notes).strip()
    setup = str(out.get("setup") or "").strip()
    # Models answer "none" rather than "" for an optional field; that is not a command.
    if setup and setup.lower().strip(".") not in ("none", "n/a", "no", "na", "nothing"):
        case.setup = [setup]
    rubric = str(out.get("rubric") or "").strip()
    if rubric:
        for check in case.checks:
            if check.get("type") == "llm_judge":
                check["rubric"] = rubric
                break
        else:
            case.checks.append({"type": "llm_judge", "name": "meets_rubric", "rubric": rubric})
    return case
