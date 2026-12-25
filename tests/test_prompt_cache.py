"""Unit tests for aid_toolkit.prompt_cache."""

import pytest

from aid_toolkit.prompt_cache import estimate_prompt_cache_savings


def test_estimate_prompt_cache_savings_high_prefix_ratio() -> None:
    res = estimate_prompt_cache_savings(
        monthly_requests=100_000,
        shared_prefix_tokens=4_000,
        dynamic_input_tokens=500,
        input_price_per_1m_usd=3.0,
        cached_read_discount=0.90,
        cache_hit_ratio=0.90,
    )
    assert res.baseline_monthly_usd == 1350.0
    assert res.monthly_savings_usd > 900.0
    assert res.savings_percent > 70.0


def test_prompt_cache_validation() -> None:
    with pytest.raises(ValueError):
        estimate_prompt_cache_savings(0, 1000, 100)
    with pytest.raises(ValueError):
        estimate_prompt_cache_savings(100, 1000, 100, cache_hit_ratio=1.5)
