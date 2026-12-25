"""Zero-dependency Multi-Model LLM Cost, Latency & Context-Window Router.

Routes agent tasks across fast, balanced, and reasoning model tiers based on
estimated token count, required capability tier, latency SLA, and cost ceiling,
and calculates projected savings against a frontier-only baseline.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Sequence


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    tier: str  # fast | balanced | reasoning
    context_window: int
    input_cost_per_1m: float
    output_cost_per_1m: float
    p95_ttft_ms: int
    supports_tools: bool = True


DEFAULT_CATALOG: Sequence[ModelSpec] = (
    ModelSpec("fast-mini", "fast", 128_000, 0.15, 0.60, 220),
    ModelSpec("balanced-pro", "balanced", 200_000, 1.25, 5.00, 480),
    ModelSpec("reasoning-max", "reasoning", 1_000_000, 3.00, 15.00, 950),
)

TIER_ORDER = {"fast": 0, "balanced": 1, "reasoning": 2}


def estimate_call_cost(spec: ModelSpec, input_tokens: int, output_tokens: int) -> float:
    return (input_tokens * spec.input_cost_per_1m + output_tokens * spec.output_cost_per_1m) / 1_000_000.0


def route_request(
    input_tokens: int,
    expected_output_tokens: int = 500,
    min_tier: str = "fast",
    max_ttft_ms: int | None = None,
    max_cost_usd: float | None = None,
    catalog: Sequence[ModelSpec] = DEFAULT_CATALOG,
) -> Dict[str, Any]:
    """Select the lowest-cost eligible model meeting context, tier, and latency SLAs."""
    if input_tokens < 1 or expected_output_tokens < 1:
        raise ValueError("input_tokens and expected_output_tokens must be >= 1")
    if min_tier not in TIER_ORDER:
        raise ValueError(f"min_tier must be one of {sorted(TIER_ORDER)}")

    total_tokens = input_tokens + expected_output_tokens
    min_rank = TIER_ORDER[min_tier]

    eligible: List[tuple[float, ModelSpec]] = []
    for spec in catalog:
        if TIER_ORDER[spec.tier] < min_rank:
            continue
        if spec.context_window < total_tokens:
            continue
        if max_ttft_ms is not None and spec.p95_ttft_ms > max_ttft_ms:
            continue
        cost = estimate_call_cost(spec, input_tokens, expected_output_tokens)
        if max_cost_usd is not None and cost > max_cost_usd:
            continue
        eligible.append((cost, spec))

    if not eligible:
        raise ValueError("No model in catalog satisfies the requested routing constraints")

    eligible.sort(key=lambda item: (item[0], item[1].p95_ttft_ms))
    chosen_cost, chosen = eligible[0]
    fallbacks = [m.model_id for _, m in eligible[1:]]

    frontier = max(catalog, key=lambda m: estimate_call_cost(m, input_tokens, expected_output_tokens))
    baseline_cost = estimate_call_cost(frontier, input_tokens, expected_output_tokens)
    savings_pct = ((baseline_cost - chosen_cost) / baseline_cost * 100.0) if baseline_cost > 0 else 0.0

    return {
        "selected_model": asdict(chosen),
        "fallback_models": fallbacks,
        "estimated_cost_usd": round(chosen_cost, 6),
        "frontier_baseline_usd": round(baseline_cost, 6),
        "savings_percent": round(savings_pct, 2),
    }
