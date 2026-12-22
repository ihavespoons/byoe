"""Baselines and regression gating.

A benchmark run answers "how good is this model". A gate answers the question you
actually ask in CI or before swapping a model: "did this get worse".

Baselines are snapshots keyed by target x case, so they are portable JSON: commit
one next to the cases, or keep a named one in the index DB.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

BASELINE_VERSION = 1


@dataclass
class Entry:
    target: str
    case: str
    runs: int
    pass_rate: float
    score: float
    cost_per_run: float
    checks: dict[str, dict[str, Any]] = field(default_factory=dict)

    @classmethod
    def from_aggregate(cls, row: dict[str, Any]) -> "Entry":
        return cls(
            target=str(row["target"]),
            case=str(row["case"]),
            runs=int(row.get("runs") or 0),
            pass_rate=float(row.get("pass_rate") or 0.0),
            score=float(row.get("score") or 0.0),
            cost_per_run=float(row.get("cost_per_run") or 0.0),
            checks={str(k): dict(v) for k, v in (row.get("checks") or {}).items()},
        )

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "target": self.target, "case": self.case, "runs": self.runs,
            "pass_rate": round(self.pass_rate, 4), "score": round(self.score, 4),
            "cost_per_run": round(self.cost_per_run, 6)}
        if self.checks:
            out["checks"] = {name: {"kind": c.get("kind", ""),
                                    "rate": round(float(c.get("rate") or 0.0), 4),
                                    "passed": c.get("passed", 0), "total": c.get("total", 0)}
                             for name, c in sorted(self.checks.items())}
        return out


@dataclass
class Baseline:
    name: str
    created_at: str
    entries: dict[tuple[str, str], Entry] = field(default_factory=dict)

    @classmethod
    def from_aggregates(cls, name: str, aggregates: Iterable[dict[str, Any]],
                        created_at: str | None = None) -> "Baseline":
        return cls(
            name=name,
            created_at=created_at or datetime.now(timezone.utc).isoformat(timespec="seconds"),
            entries={(e.target, e.case): e
                     for e in (Entry.from_aggregate(a) for a in aggregates)},
        )

    def as_dict(self) -> dict[str, Any]:
        return {"version": BASELINE_VERSION, "name": self.name, "created_at": self.created_at,
                "entries": [e.as_dict() for e in sorted(
                    self.entries.values(), key=lambda e: (e.target, e.case))]}

    def write(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.as_dict(), indent=2) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path, name: str | None = None) -> "Baseline":
        """The name recorded inside the file wins over the filename.

        Snapshot files get renamed and copied (ci.json, ci-v2.json), so the label a
        gate reports must survive that.
        """
        payload = json.loads(path.expanduser().read_text(encoding="utf-8"))
        return cls.load_payload(payload, name=name or payload.get("name") or path.stem)

    @classmethod
    def load_payload(cls, raw: dict[str, Any], name: str | None = None) -> "Baseline":
        version = int(raw.get("version") or 0)
        if version != BASELINE_VERSION:
            raise ValueError(f"baseline has version {version}, expected {BASELINE_VERSION}")
        return cls(
            name=name or str(raw.get("name") or "default"),
            created_at=str(raw.get("created_at") or ""),
            entries={(e["target"], e["case"]): Entry(
                target=str(e["target"]), case=str(e["case"]), runs=int(e.get("runs") or 0),
                pass_rate=float(e.get("pass_rate") or 0.0), score=float(e.get("score") or 0.0),
                cost_per_run=float(e.get("cost_per_run") or 0.0),
                checks={str(k): dict(v) for k, v in (e.get("checks") or {}).items()},
            ) for e in raw.get("entries") or []},
        )


@dataclass
class Tolerances:
    # Absolute drops/rises: 0.05 pass drop allows five points of noise.
    max_pass_drop: float = 0.05
    max_score_drop: float = 0.02
    # Relative: 0.25 allows a 25% cost rise.
    max_cost_rise: float = 0.25
    # Absolute floor, independent of the baseline.
    min_pass_rate: float = 0.0
    ignore_cost: bool = False
    # Per-check pass-rate drop allowed (0 = any drop in a named check is reported).
    max_check_drop: float = 0.0
    # Fail the gate on a per-check regression even when case-level rates hold.
    fail_on_check_drop: bool = True


@dataclass
class CheckDelta:
    """One named check inside one case: what a regression is actually about."""
    name: str
    kind: str
    verdict: str  # ok | regressed | improved | new | missing
    before_rate: float | None
    after_rate: float | None
    detail: str = ""

    @property
    def delta(self) -> float | None:
        if self.before_rate is None or self.after_rate is None:
            return None
        return self.after_rate - self.before_rate

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "kind": self.kind, "verdict": self.verdict,
                "before_rate": self.before_rate, "after_rate": self.after_rate,
                "delta": self.delta, "detail": self.detail}


def diff_checks(before: dict[str, dict[str, Any]] | None,
                after: dict[str, dict[str, Any]] | None,
                max_drop: float = 0.0) -> list[CheckDelta]:
    """Compare per-check pass rates, naming each check that moved.

    A check that went from 5/5 to 0/5 is the regression; `max_drop` allows a little
    flakiness (0 means any drop counts). Checks missing from either side are called
    out: a check that vanished from a case is as suspicious as a deleted case.
    """
    before = before or {}
    after = after or {}
    out: list[CheckDelta] = []
    for name in sorted(set(before) | set(after)):
        b, a = before.get(name), after.get(name)
        if b is None:
            out.append(CheckDelta(name, str((a or {}).get("kind") or ""), "new",
                                  None, float((a or {}).get("rate") or 0.0),
                                  str((a or {}).get("detail") or "")[:200]))
            continue
        if a is None:
            out.append(CheckDelta(name, str(b.get("kind") or ""), "missing",
                                  float(b.get("rate") or 0.0), None, ""))
            continue
        brate, arate = float(b.get("rate") or 0.0), float(a.get("rate") or 0.0)
        drop = brate - arate
        if drop > max_drop + 1e-9:
            verdict = "regressed"
        elif arate > brate + 1e-9:
            verdict = "improved"
        else:
            verdict = "ok"
        out.append(CheckDelta(name, str(a.get("kind") or b.get("kind") or ""), verdict,
                              brate, arate, str(a.get("detail") or "")[:200]))
    return out


@dataclass
class Delta:
    target: str
    case: str
    verdict: str  # ok | regressed | improved | new | missing
    reasons: list[str]
    before: Entry | None
    after: Entry | None
    checks: list[CheckDelta] = field(default_factory=list)

    @property
    def failed_checks(self) -> list[CheckDelta]:
        return [c for c in self.checks if c.verdict in ("regressed", "missing")]

    @property
    def pass_delta(self) -> float | None:
        if self.before is None or self.after is None:
            return None
        return self.after.pass_rate - self.before.pass_rate

    @property
    def score_delta(self) -> float | None:
        if self.before is None or self.after is None:
            return None
        return self.after.score - self.before.score

    @property
    def cost_delta_pct(self) -> float | None:
        if self.before is None or self.after is None or not self.before.cost_per_run:
            return None
        return (self.after.cost_per_run - self.before.cost_per_run) / self.before.cost_per_run

    def as_dict(self) -> dict[str, Any]:
        return {
            "target": self.target, "case": self.case, "verdict": self.verdict,
            "reasons": self.reasons,
            "before": self.before.as_dict() if self.before else None,
            "after": self.after.as_dict() if self.after else None,
            "pass_delta": self.pass_delta, "score_delta": self.score_delta,
            "cost_delta_pct": self.cost_delta_pct,
            "failed_checks": [c.as_dict() for c in self.failed_checks],
            "checks": [c.as_dict() for c in self.checks],
        }


@dataclass
class GateReport:
    baseline: Baseline
    deltas: list[Delta]
    tolerances: Tolerances

    @property
    def failures(self) -> list[Delta]:
        return [d for d in self.deltas if d.verdict in ("regressed", "missing")]

    @property
    def ok(self) -> bool:
        return not self.failures

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for d in self.deltas:
            out[d.verdict] = out.get(d.verdict, 0) + 1
        return out

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "baseline": {"name": self.baseline.name, "created_at": self.baseline.created_at},
            "counts": self.counts(),
            "tolerances": vars(self.tolerances),
            "deltas": [d.as_dict() for d in self.deltas],
        }


def compare(baseline: Baseline, current: Sequence[dict[str, Any]],
            tolerances: Tolerances | None = None) -> GateReport:
    """Diff current aggregates against a baseline, one target x case at a time."""
    tol = tolerances or Tolerances()
    after = {(e.target, e.case): e
             for e in (Entry.from_aggregate(a) for a in current)}
    keys = sorted(set(baseline.entries) | set(after))
    deltas: list[Delta] = []

    for key in keys:
        before = baseline.entries.get(key)
        now = after.get(key)
        target, case = key
        reasons: list[str] = []

        if before is None:
            deltas.append(Delta(target, case, "new", ["not in baseline"], None, now))
            continue
        if now is None:
            # Dropping a case is how a regression hides: the suite "still passes".
            deltas.append(Delta(target, case, "missing",
                                ["in baseline but not in this run"], before, None))
            continue

        verdict = "ok"
        pass_drop = before.pass_rate - now.pass_rate
        score_drop = before.score - now.score
        cost_rise = (now.cost_per_run - before.cost_per_run) / before.cost_per_run \
            if before.cost_per_run else 0.0

        if pass_drop > tol.max_pass_drop + 1e-9:
            reasons.append(f"pass rate {before.pass_rate:.0%} -> {now.pass_rate:.0%} "
                           f"(-{pass_drop:.0%} > {tol.max_pass_drop:.0%})")
        if score_drop > tol.max_score_drop + 1e-9:
            reasons.append(f"score {before.score:.2f} -> {now.score:.2f} "
                           f"(-{score_drop:.2f} > {tol.max_score_drop:.2f})")
        if not tol.ignore_cost and cost_rise > tol.max_cost_rise + 1e-9:
            reasons.append(f"cost/run ${before.cost_per_run:.4f} -> ${now.cost_per_run:.4f} "
                           f"(+{cost_rise:.0%} > {tol.max_cost_rise:.0%})")
        if tol.min_pass_rate and now.pass_rate < tol.min_pass_rate:
            reasons.append(f"pass rate {now.pass_rate:.0%} below floor {tol.min_pass_rate:.0%}")

        # Per-check detail: name the rubric line, not just the case.
        check_deltas = diff_checks(before.checks, now.checks, tol.max_check_drop)
        broken = [c for c in check_deltas if c.verdict in ("regressed", "missing")]
        if broken and tol.fail_on_check_drop:
            for c in broken:
                if c.verdict == "missing":
                    reasons.append(f"check {c.name!r} disappeared from the case")
                else:
                    why = f" — {c.detail}" if c.detail else ""
                    reasons.append(
                        f"check {c.name!r} {c.before_rate:.0%} -> {c.after_rate:.0%}{why}")

        if reasons:
            verdict = "regressed"
        elif (now.pass_rate > before.pass_rate + 1e-9
              or now.score > before.score + 1e-9
              or cost_rise < -0.05):
            verdict = "improved"
        deltas.append(Delta(target, case, verdict, reasons, before, now, check_deltas))

    return GateReport(baseline=baseline, deltas=deltas, tolerances=tol)
