"""
Shared helpers for the four signal agents (Market / News / Economic / OnChain).

Eliminates copy-pasted boilerplate: every agent calls the LLM, parses the
JSON, validates the signal, and clamps the confidence. They only differ
in their data and base prompts.
"""

from config import call_claude
from graph.utils import parse_json_safely


def run_signal_agent(prompt: str, agent_label: str) -> tuple[str | None, float | None, list[str]]:
    """
    Call Claude with the prompt and parse a {signal, confidence, reasons} JSON.

    Returns (signal, confidence, reasons), or (None, None, [error_message]) on
    any failure — never raises. Both `signal` and `confidence` are validated
    (signal must be bullish/bearish; confidence is clamped to [0, 1]).
    """
    try:
        text   = call_claude(prompt)
        parsed = parse_json_safely(text)

        signal     = (parsed.get("signal") or "").lower()
        confidence = min(1.0, max(0.0, float(parsed.get("confidence") or 0.0)))
        reasons    = parsed.get("reasons") or []

        if signal not in ("bullish", "bearish"):
            raise ValueError(f"Invalid signal from {agent_label} agent: '{signal}'")

        print(f"  Signal: {signal} ({confidence:.0%})")
        return signal, confidence, reasons

    except Exception as e:
        print(f"  ERROR: {agent_label} LLM call failed: {e}")
        return None, None, [f"{agent_label} agent unavailable: {e}"]
