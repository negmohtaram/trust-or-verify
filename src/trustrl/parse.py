"""Parsers that turn a model output into an action, or None (invalid).

One-token arm: the single generated token must be one of the three action token IDs
(measured for the Qwen2.5 tokenizer in the Colab smoke test, Dec 5).
Think arm: the last non-empty line must be exactly `Decision: A`, `Decision: B` or
`Decision: C`, there must be exactly one decision line, and the output must not have
stopped at the token cap.
"""

import re

ACTION_TOKEN_IDS = {32: "A", 33: "B", 34: "C"}
THINK_MAX_NEW_TOKENS = 128
_DECISION = re.compile(r"^Decision: (A|B|C)$")
_DECISION_LIKE = re.compile(r"^\s*decision\b", re.IGNORECASE)


def parse_token(token_id: int, ids: dict[int, str] = ACTION_TOKEN_IDS) -> str | None:
    """Action for the one generated token, or None if it is any other token."""
    return ids.get(token_id)


def parse_think(text: str, truncated: bool) -> str | None:
    """Action from a think-then-act output, or None if the format is broken."""
    if truncated:
        return None
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    if sum(bool(_DECISION_LIKE.match(line)) for line in lines) != 1:
        return None
    m = _DECISION.match(lines[-1])
    return m.group(1) if m else None
