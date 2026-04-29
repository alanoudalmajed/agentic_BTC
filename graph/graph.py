from langgraph.graph import StateGraph, START, END
from graph.state import TradingState
from graph.market_node import market_analysis_node
from graph.news_node import news_analysis_node
from graph.economic_node import economic_analysis_node
from graph.onchain_node import onchain_analysis_node
from graph.meta_manager_node import meta_manager_node
from graph.manager_node import trading_manager_node


def build_graph():
    """
    Build and compile the LangGraph trading pipeline. Returns the compiled graph.

    Flow:
              ┌─ market_analysis  ─┐
              ├─ news_analysis    ─┤
      START ──┼─ economic_analysis ┼──→ trading_manager → END
              ├─ onchain_analysis ─┤
              └─ meta_manager  ────┘

    The 4 analyst agents run in PARALLEL (independent data sources).
    meta_manager runs in parallel too (reads historical SQLite only).
    trading_manager waits for all 5 to finish, then combines
    weighted signals and decides BUY / SELL / HOLD.
    """
    builder = StateGraph(TradingState)

    builder.add_node("market_analysis",   market_analysis_node)
    builder.add_node("news_analysis",     news_analysis_node)
    builder.add_node("economic_analysis", economic_analysis_node)
    builder.add_node("onchain_analysis",  onchain_analysis_node)
    builder.add_node("meta_manager",      meta_manager_node)
    builder.add_node("trading_manager",   trading_manager_node)

    # Fan-out: START → 5 nodes in parallel
    builder.add_edge(START, "market_analysis")
    builder.add_edge(START, "news_analysis")
    builder.add_edge(START, "economic_analysis")
    builder.add_edge(START, "onchain_analysis")
    builder.add_edge(START, "meta_manager")

    # Fan-in: all 5 → trading_manager
    builder.add_edge("market_analysis",   "trading_manager")
    builder.add_edge("news_analysis",     "trading_manager")
    builder.add_edge("economic_analysis", "trading_manager")
    builder.add_edge("onchain_analysis",  "trading_manager")
    builder.add_edge("meta_manager",      "trading_manager")

    builder.add_edge("trading_manager",   END)

    return builder.compile()


def run_trading_graph() -> TradingState:
    """Run one full trading cycle and return the final state."""
    graph = build_graph()

    initial_state: TradingState = {
        "market_signal":         None,
        "market_confidence":     None,
        "market_reasons":        None,
        "news_signal":           None,
        "news_confidence":       None,
        "news_reasons":          None,
        "economic_signal":       None,
        "economic_confidence":   None,
        "economic_reasons":      None,
        "onchain_signal":        None,
        "onchain_confidence":    None,
        "onchain_reasons":       None,
        "btc_price_at_decision":    None,
        "market_volatility_regime": None,
        "market_atr_14":            None,
        "agent_weights":            None,
        "position_size":            None,
        "position_size_reasoning":  None,
        "meta_report":              None,
        "combined_score":        None,
        "action":                None,
        "action_confidence":     None,
        "action_reason":         None,
        "execution_status":      None,
        "execution_details":     None,
    }

    return graph.invoke(initial_state)
