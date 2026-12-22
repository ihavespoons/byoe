"""Token pricing.

Harnesses report cost only sometimes: Claude Code writes `cost-state` totals,
omp writes `usage.cost` per message (zero under subscription auth). When a model
reports nothing we price its tokens here so every cost column is populated.

Prices are USD per million tokens: (input, output, cache_read, cache_write).
Override wholesale with BYOE_PRICES='{"opus":[15,75,1.5,18.75]}'.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Sequence

DEFAULT_PRICES: list[tuple[str, tuple[float, float, float, float]]] = [
    (r"opus", (15.0, 75.0, 1.5, 18.75)),
    (r"sonnet", (3.0, 15.0, 0.3, 3.75)),
    (r"haiku", (1.0, 5.0, 0.1, 1.25)),
    (r"gpt-5\.2|gpt-5-2", (1.25, 10.0, 0.125, 0.0)),
    (r"gpt-5", (1.25, 10.0, 0.125, 0.0)),
    (r"o[34]", (2.5, 10.0, 0.25, 0.0)),
    (r"gemini.*(?:pro|2\.5)", (1.25, 10.0, 0.31, 0.0)),
    (r"gemini.*flash", (0.3, 2.5, 0.075, 0.0)),
]


def _table() -> list[tuple[str, tuple[float, float, float, float]]]:
    raw = os.environ.get("BYOE_PRICES")
    if not raw:
        return DEFAULT_PRICES
    try:
        over = json.loads(raw)
        return [(re.escape(k), tuple(float(x) for x in v)) for k, v in over.items()]  # type: ignore[arg-type]
    except (json.JSONDecodeError, TypeError, ValueError):
        return DEFAULT_PRICES


def price_for(model: str | None) -> tuple[float, float, float, float] | None:
    if not model:
        return None
    name = model.lower()
    for pattern, prices in _table():
        if re.search(pattern, name):
            return prices
    return None


def estimate(models: Sequence[str] | str | None, usage: Any) -> float | None:
    """Cost for a Usage-like object (`input`, `output`, `cache_read`, `cache_write`)."""
    if usage is None:
        return None
    candidates = [models] if isinstance(models, str) else list(models or [])
    for model in candidates:
        prices = price_for(model)
        if not prices:
            continue
        inp, out, cr, cw = prices
        return round(
            (usage.input * inp + usage.output * out
             + usage.cache_read * cr + usage.cache_write * cw) / 1_000_000, 8)
    return None
