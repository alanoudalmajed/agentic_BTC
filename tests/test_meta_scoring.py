"""
Unit tests for graph.meta_scoring — pure-math weight derivation.
Deliberately offline: no DB, no LLM.
"""

import pytest

from graph.meta_scoring import (
    _score_agents, _scores_to_weights, _clamp_weights,
    _get_previous_weights, _weight_changes,
)


# ── _score_agents ────────────────────────────────────────────────────────────

def _trade(action, pnl, **signals):
    """Helper: build a single executed trade row with arbitrary signals."""
    row = {
        "execution_status": "executed",
        "action": action,
        "pnl_usdt": pnl,
    }
    row.update(signals)
    return row


def test_score_agents_rewards_correct_profitable():
    rows = [
        _trade("BUY", 50,
               market_signal="bullish",   market_confidence=0.8,
               news_signal="bullish",     news_confidence=0.6,
               economic_signal="bullish", economic_confidence=0.7,
               onchain_signal="bullish",  onchain_confidence=0.5),
    ]
    scores = _score_agents(rows)
    # All four agents called bullish and trade was profitable BUY → +confidence
    assert scores["market"]["score"]   == pytest.approx(0.8)
    assert scores["news"]["score"]     == pytest.approx(0.6)
    assert scores["economic"]["score"] == pytest.approx(0.7)
    assert scores["onchain"]["score"]  == pytest.approx(0.5)
    assert all(s["wins"] == 1 for s in scores.values())


def test_score_agents_punishes_wrong_direction():
    rows = [
        _trade("BUY", 100,
               market_signal="bearish",  market_confidence=0.9,  # wrong: bearish before BUY
               news_signal="bullish",    news_confidence=0.7),    # right
    ]
    scores = _score_agents(rows)
    assert scores["market"]["score"] == pytest.approx(-0.9)
    assert scores["news"]["score"]   == pytest.approx(0.7)


def test_score_agents_correct_but_unprofitable_half_penalty():
    rows = [
        _trade("BUY", -10,
               market_signal="bullish", market_confidence=0.6),   # right direction, lost money
    ]
    scores = _score_agents(rows)
    assert scores["market"]["score"] == pytest.approx(-0.30)   # -0.6 * 0.5
    assert scores["market"]["losses"] == 1


# ── _scores_to_weights ──────────────────────────────────────────────────────

def test_weights_sum_to_one():
    scores = {n: {"score": 0.5} for n in ("market", "news", "economic", "onchain")}
    w = _scores_to_weights(scores)
    assert sum(w.values()) == pytest.approx(1.0, abs=0.01)


def test_weights_handle_negative_scores():
    scores = {
        "market":   {"score": -2.0},
        "news":     {"score":  1.0},
        "economic": {"score":  0.5},
        "onchain":  {"score": -0.5},
    }
    w = _scores_to_weights(scores)
    assert sum(w.values()) == pytest.approx(1.0, abs=0.01)
    # News had the best score → should not be the smallest weight
    assert w["news"] >= w["market"]


# ── _clamp_weights ───────────────────────────────────────────────────────────

def test_clamp_weights_respects_min_max():
    raw = {"market": 0.99, "news": 0.0, "economic": 0.005, "onchain": 0.005}
    w = _clamp_weights(raw)
    assert sum(w.values()) == pytest.approx(1.0, abs=0.01)
    # No weight should exceed 60% after clamp + normalize
    assert max(w.values()) <= 0.61   # allow tiny rounding slack


def test_clamp_weights_fills_missing_agents():
    """If LLM forgets an agent, fall back to equal weight."""
    raw = {"market": 0.50}  # missing news/economic/onchain
    w = _clamp_weights(raw)
    assert set(w.keys()) == {"market", "news", "economic", "onchain"}
    assert sum(w.values()) == pytest.approx(1.0, abs=0.01)


# ── _get_previous_weights ───────────────────────────────────────────────────

def test_previous_weights_parses_percent_strings():
    rows = [{
        "market_weight":   "30.0%",
        "news_weight":     "20.0%",
        "economic_weight": "30.0%",
        "onchain_weight":  "20.0%",
    }]
    w = _get_previous_weights(rows)
    assert w["market"]   == pytest.approx(0.30)
    assert w["news"]     == pytest.approx(0.20)
    assert w["economic"] == pytest.approx(0.30)
    assert w["onchain"]  == pytest.approx(0.20)


def test_previous_weights_renormalizes_legacy_rows():
    """Old rows with onchain_weight = 0 should renormalize to sum=1."""
    rows = [{
        "market_weight":   "33.3%",
        "news_weight":     "33.3%",
        "economic_weight": "33.4%",
        "onchain_weight":  "0%",
    }]
    w = _get_previous_weights(rows)
    assert sum(w.values()) == pytest.approx(1.0, abs=0.01)
    assert w["onchain"] == 0.0


def test_previous_weights_returns_none_when_empty():
    assert _get_previous_weights([]) is None
    assert _get_previous_weights([{}]) is None


# ── _weight_changes ──────────────────────────────────────────────────────────

def test_weight_changes_first_run_has_no_prev():
    msgs = _weight_changes(None, {"market": 0.25, "news": 0.25, "economic": 0.25, "onchain": 0.25})
    assert len(msgs) == 1
    assert "First weight" in msgs[0]


def test_weight_changes_detects_unchanged():
    prev = {"market": 0.25, "news": 0.25, "economic": 0.25, "onchain": 0.25}
    curr = {"market": 0.25, "news": 0.25, "economic": 0.25, "onchain": 0.25}
    msgs = _weight_changes(prev, curr)
    assert all("unchanged" in m for m in msgs)
