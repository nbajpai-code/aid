"""Tests for the multi-model LLM cost, latency, and context-window router."""

from __future__ import annotations

import pytest

from aid_toolkit.router import route_request


def test_routes_small_fast_request_to_cheapest_model() -> None:
    res = route_request(input_tokens=4000, expected_output_tokens=500, min_tier="fast")
    assert res["selected_model"]["model_id"] == "fast-mini"
    assert res["savings_percent"] > 90.0
    assert len(res["fallback_models"]) == 2


def test_long_context_promotes_to_reasoning_model() -> None:
    res = route_request(input_tokens=300_000, expected_output_tokens=2000, min_tier="fast")
    assert res["selected_model"]["model_id"] == "reasoning-max"


def test_impossible_constraints_raise() -> None:
    with pytest.raises(ValueError):
        route_request(input_tokens=1000, min_tier="reasoning", max_ttft_ms=100)
    with pytest.raises(ValueError):
        route_request(input_tokens=0)
