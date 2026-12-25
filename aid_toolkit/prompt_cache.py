"""Prompt-caching FinOps token-savings and monthly LLM spend projection estimator."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict


@dataclass(frozen=True)
class PromptCacheSavings:
    """Monthly FinOps comparison with vs without LLM prefix prompt caching."""

    monthly_requests: int
    shared_prefix_tokens: int
    dynamic_input_tokens: int
    cache_hit_ratio: float
    baseline_monthly_usd: float
    cached_monthly_usd: float
    monthly_savings_usd: float
    savings_percent: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def estimate_prompt_cache_savings(
    monthly_requests: int,
    shared_prefix_tokens: int,
    dynamic_input_tokens: int,
    input_price_per_1m_usd: float = 3.0,
    cached_read_discount: float = 0.90,
    cache_hit_ratio: float = 0.85,
) -> PromptCacheSavings:
    """Estimate monthly input-token cost savings from prefix prompt caching."""
    if monthly_requests <= 0 or shared_prefix_tokens < 0 or dynamic_input_tokens < 0:
        raise ValueError("monthly_requests > 0 and token counts >= 0 required.")
    if input_price_per_1m_usd < 0:
        raise ValueError("input_price_per_1m_usd must be non-negative.")
    if not (0.0 <= cached_read_discount <= 1.0) or not (0.0 <= cache_hit_ratio <= 1.0):
        raise ValueError("cached_read_discount and cache_hit_ratio must be in [0.0, 1.0].")

    total_input_per_req = shared_prefix_tokens + dynamic_input_tokens
    baseline_tokens = monthly_requests * total_input_per_req
    baseline_usd = (baseline_tokens / 1_000_000.0) * input_price_per_1m_usd

    cached_prefix_tokens = monthly_requests * shared_prefix_tokens * cache_hit_ratio
    uncached_tokens = baseline_tokens - cached_prefix_tokens
    cached_usd = (
        (uncached_tokens / 1_000_000.0) * input_price_per_1m_usd
        + (cached_prefix_tokens / 1_000_000.0) * input_price_per_1m_usd * (1.0 - cached_read_discount)
    )
    savings_usd = max(0.0, baseline_usd - cached_usd)
    pct = (100.0 * savings_usd / baseline_usd) if baseline_usd > 0 else 0.0

    return PromptCacheSavings(
        monthly_requests=monthly_requests,
        shared_prefix_tokens=shared_prefix_tokens,
        dynamic_input_tokens=dynamic_input_tokens,
        cache_hit_ratio=round(cache_hit_ratio, 3),
        baseline_monthly_usd=round(baseline_usd, 2),
        cached_monthly_usd=round(cached_usd, 2),
        monthly_savings_usd=round(savings_usd, 2),
        savings_percent=round(pct, 2),
    )
