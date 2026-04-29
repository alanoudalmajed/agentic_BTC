import json
import re


def parse_json_safely(text: str) -> dict:
    """Best-effort JSON extraction from an LLM response.

    Handles three common shapes:
      1. plain JSON
      2. JSON wrapped in ```json ... ``` fences
      3. JSON embedded in prose ("Here is the result: { ... }")

    For (3) we extract the first balanced top-level `{...}` block by counting
    braces, ignoring those inside string literals.
    """
    text = (text or "").strip()
    # Strip a leading ```json / ``` fence and a trailing ``` fence if present.
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text).strip()

    # Fast path: the cleaned text already parses.
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Fallback: walk the string and pull out the first balanced { ... } block.
    start = text.find("{")
    if start == -1:
        raise ValueError("No JSON object found in response.")
    depth     = 0
    in_string = False
    escape    = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start : i + 1])
    raise ValueError("Unterminated JSON object in response.")
