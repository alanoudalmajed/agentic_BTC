"""
Unit tests for the scoring helpers in graph.meta_manager_node.
Deliberately offline: no DB, no LLM. (These were previously in
graph.meta_scoring before that file was merged into the node.)
"""

import pytest

from graph.meta_manager_node import (
    _score_agents, _scores_to_weights, _clamp_weights,
    _get_previous_weights, _weight_changes,
)


# ── _score_agents ────────────────────────────────────────────────────────────
#
# Scoring no longer depends on the executed action or P&L — it compares each
# agent's signal against where BTC actually went a few days later, looked up
# from the next available trade row's `btc_price`. The tests therefore need
# at least two rows (the row to grade + a future row to grade against), and
# they parameterise the future BTC price directly.

def _row(date, btc_price, **signals):
    """Build a history row with the date / price / per-agent signals we care about."""
    row = {
        "date": date,
        "btc_price": btc_price,
        "execution_status": "executed",   # kept for back-compat readers
        "action": signals.pop("action", "BUY"),
    }
    row.update(signals)
    return row


def test_score_agents_rewards_correct_consensus():
    # BTC moves UP from 70k→72k between t and t+3d. All 4 agents called
    # bullish → all get +confidence × 1.0 (consensus → no divergence bonus).
    rows = [
        _row("2026-04-01", 70000,
             market_signal="bullish",   market_confidence=0.8,
             news_signal="bullish",     news_confidence=0.6,
             economic_signal="bullish", economic_confidence=0.7,
             onchain_signal="bullish",  onchain_confidence=0.5),
        _row("2026-04-04", 72000),       # +3 days, future price
    ]
    scores = _score_agents(rows)
    assert scores["market"]["score"]   == pytest.approx(0.8)
    assert scores["news"]["score"]     == pytest.approx(0.6)
    assert scores["economic"]["score"] == pytest.approx(0.7)
    assert scores["onchain"]["score"]  == pytest.approx(0.5)
    assert all(s["wins"] == 1 for s in scores.values())


def test_score_agents_punishes_wrong_direction():
    # BTC went UP; market said bearish (wrong) → -0.9; news said bullish (right).
    # Continuous formula: 2 agents issued signals, 1 correct → consensus_rate=0.5,
    # multiplier = 1 + (1 - 0.5) = 1.5. So news gets 0.7 * 1.5 = 1.05.
    rows = [
        _row("2026-04-01", 70000,
             market_signal="bearish",  market_confidence=0.9,
             news_signal="bullish",    news_confidence=0.7),
        _row("2026-04-04", 75000),
    ]
    scores = _score_agents(rows)
    assert scores["market"]["score"] == pytest.approx(-0.9)
    assert scores["news"]["score"]   == pytest.approx(0.7 * 1.5)   # 1 of 2 → 1.5x
    assert scores["news"]["wins"]    == 1
    assert scores["market"]["losses"] == 1


def test_score_agents_solo_dissenter_gets_continuous_bonus():
    # 3 agents bullish, 1 bearish. BTC goes DOWN. The lone bearish agent is
    # the only one right out of 4 issued signals.
    # Continuous formula: consensus_rate = 1/4 = 0.25, multiplier = 1.75.
    rows = [
        _row("2026-04-01", 70000,
             market_signal="bullish",  market_confidence=0.8,
             news_signal="bullish",    news_confidence=0.7,
             economic_signal="bullish", economic_confidence=0.6,
             onchain_signal="bearish",  onchain_confidence=0.9),
        _row("2026-04-04", 65000),     # BTC dropped
    ]
    scores = _score_agents(rows)
    # The 3 wrong agents: full -conf each
    assert scores["market"]["score"]   == pytest.approx(-0.8)
    assert scores["news"]["score"]     == pytest.approx(-0.7)
    assert scores["economic"]["score"] == pytest.approx(-0.6)
    # On-chain was 1 of 4 correct → multiplier 1.75 → +0.9 * 1.75 = 1.575
    assert scores["onchain"]["score"]  == pytest.approx(0.9 * 1.75)
    assert scores["onchain"]["wins"]   == 1


def test_score_agents_skips_rows_without_future_price():
    # Single row → no future to grade against → all skipped, score=0.
    rows = [
        _row("2026-04-01", 70000,
             market_signal="bullish", market_confidence=0.6),
    ]
    scores = _score_agents(rows)
    assert all(d["trades"] == 0 for d in scores.values())
    assert scores["market"]["score"] == 0.0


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
