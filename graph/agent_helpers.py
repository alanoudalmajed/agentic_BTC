"""
Shared helpers for the four signal agents (Market / News / Economic / OnChain).

Eliminates copy-pasted boilerplate: every agent calls the LLM, parses the
JSON, validates the signal, and clamps the confidence. They only differ
in their data and base prompts.
"""

from config import AGENT_MODEL, call_claude_with_meta
from graph.utils import parse_json_safely


def run_signal_agent(
    prompt: str, agent_label: str
) -> tuple[str | None, float | None, list[str], str, dict]:
    """
    Call Claude with the prompt and parse a {signal, confidence, reasons} JSON.

    Returns (signal, confidence, reasons, raw_text, meta). On failure returns
    (None, None, [error_message], raw_or_empty, meta). Raw text is the LLM's
    literal response — used by the admin debug panel so we can see exactly
    what the model emitted before parsing. `meta` carries operational fields
    (model, latency_ms, tokens_in/out) and is always a dict — empty if the
    LLM call itself failed before any round-trip happened.
    """
    raw = ""
    meta: dict = {}
    try:
        raw, meta = call_claude_with_meta(prompt, model=AGENT_MODEL)
        parsed    = parse_json_safely(raw)

        signal     = (parsed.get("signal") or "").lower()
        confidence = min(1.0, max(0.0, float(parsed.get("confidence") or 0.0)))
        reasons    = parsed.get("reasons") or []

        if signal not in ("bullish", "bearish"):
            raise ValueError(f"Invalid signal from {agent_label} agent: '{signal}'")

        print(f"  Signal: {signal} ({confidence:.0%})")
        return signal, confidence, reasons, raw, meta

    except Exception as e:
        print(f"  ERROR: {agent_label} LLM call failed: {e}")
        return None, None, [f"{agent_label} agent unavailable: {e}"], raw, meta
