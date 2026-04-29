"""
Unit tests for graph.manager_node decision logic — the parts that don't
require a Binance connection or DB writes.
"""

import pytest

from graph.manager_node import compute_combined_score, _detect_conflict


# ── compute_combined_score ───────────────────────────────────────────────────

def _state(**signals):
    """Build a minimal state dict with only the fields under test."""
    base = {"agent_weights": None}   # default → equal 25% weights
    base.update(signals)
    return base


def test_score_neutral_when_no_signals():
    score, summary = compute_combined_score(_state())
    assert score == 0.5
    assert "No active agents" in summary


def test_score_max_bullish_with_all_agents_strong():
    state = _state(
        market_signal="bullish",   market_confidence=1.0,
        news_signal="bullish",     news_confidence=1.0,
        economic_signal="bullish", economic_confidence=1.0,
        onchain_signal="bullish",  onchain_confidence=1.0,
    )
    score, _ = compute_combined_score(state)
    assert score == 1.0


def test_score_max_bearish_with_all_agents_strong():
    state = _state(
        market_signal="bearish",   market_confidence=1.0,
        news_signal="bearish",     news_confidence=1.0,
        economic_signal="bearish", economic_confidence=1.0,
        onchain_signal="bearish",  onchain_confidence=1.0,
    )
    score, _ = compute_combined_score(state)
    assert score == 0.0


def test_score_balanced_signals_yield_neutral():
    state = _state(
        market_signal="bullish", market_confidence=0.8,
        news_signal="bearish",   news_confidence=0.8,
        economic_signal="bullish", economic_confidence=0.8,
        onchain_signal="bearish",  onchain_confidence=0.8,
    )
    score, _ = compute_combined_score(state)
    assert score == pytest.approx(0.5, abs=0.01)


def test_score_uses_weights_when_provided():
    """If market is heavily weighted and bullish, score should lean bullish."""
    state = _state(
        market_signal="bullish",   market_confidence=0.9,
        news_signal="bearish",     news_confidence=0.9,
        economic_signal="bearish", economic_confidence=0.5,
        onchain_signal="bearish",  onchain_confidence=0.5,
        agent_weights={"market": 0.60, "news": 0.15, "economic": 0.15, "onchain": 0.10},
    )
    score, _ = compute_combined_score(state)
    assert score > 0.5   # market's heavy weight wins


# ── _detect_conflict ─────────────────────────────────────────────────────────

def test_conflict_when_opposite_high_confidence():
    state = _state(
        market_signal="bullish", market_confidence=0.80,
        news_signal="bearish",   news_confidence=0.75,
        economic_signal="bullish", economic_confidence=0.50,
        onchain_signal="bullish",  onchain_confidence=0.50,
    )
    conflict, desc = _detect_conflict(state)
    assert conflict is True
    assert "Bullish" in desc and "Bearish" in desc


def test_no_conflict_when_all_agree():
    state = _state(
        market_signal="bullish",   market_confidence=0.90,
        news_signal="bullish",     news_confidence=0.85,
        economic_signal="bullish", economic_confidence=0.70,
        onchain_signal="bullish",  onchain_confidence=0.65,
    )
    conflict, _ = _detect_conflict(state)
    assert conflict is False


def test_no_conflict_when_disagreement_below_threshold():
    """0.50 confidence isn't strong enough to trigger conflict (threshold 0.65)."""
    state = _state(
        market_signal="bullish", market_confidence=0.50,
        news_signal="bearish",   news_confidence=0.50,
    )
    conflict, _ = _detect_conflict(state)
    assert conflict is False
