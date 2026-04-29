"""
Project-wide configuration.

Single source of truth for: model name, trading symbol, Anthropic client.
Anything users may want to tune lives here so we never grep across files.
"""

import os
from functools import lru_cache

from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

# ── Model
# claude-opus-4-7 is Anthropic's most capable model — used for every LLM call
# in the system (signal agents + meta-manager analysis + meta reviews). Swap
# to "claude-sonnet-4-6" for ~5x lower cost if signal-agent latency matters
# more than absolute reasoning quality.
MODEL_NAME = "claude-opus-4-7"

# ── Trading symbol (Binance perpetual / spot pair)
TRADING_SYMBOL = "BTCUSDT"

# ── Default token cap per LLM call. Big enough for a multi-paragraph
# meta-review or a long JSON `reasons` array; tuneable per call site.
DEFAULT_MAX_TOKENS = 4096


@lru_cache(maxsize=1)
def get_anthropic_client() -> Anthropic:
    """Return a singleton Anthropic client (cached for the process lifetime)."""
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError(
            "ANTHROPIC_API_KEY is missing. Add it to your .env file:\n"
            "    ANTHROPIC_API_KEY=sk-ant-..."
        )
    return Anthropic(api_key=api_key)


def call_claude(prompt: str, max_tokens: int = DEFAULT_MAX_TOKENS) -> str:
    """
    Send a single prompt to Claude and return the response text.

    Replaces the OpenAI Responses API one-shot pattern
    (`client.responses.create(...).output_text`). Centralises the
    SDK-specific extraction of the first text block so call sites stay
    short and identical to each other.
    """
    client   = get_anthropic_client()
    response = client.messages.create(
        model      = MODEL_NAME,
        max_tokens = max_tokens,
        messages   = [{"role": "user", "content": prompt}],
    )
    # `content` is a list of typed blocks; pick the first text one.
    for block in response.content:
        if block.type == "text":
            return block.text
    return ""
