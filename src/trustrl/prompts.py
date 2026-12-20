"""Prompts for both policy arms, built only from the visible view of an episode.

Base prompt: the task, the actions and the reward (DESIGN 4.4).
Strong prompt (baseline 4): adds that an HTTP 200 can still be stale, wrong-entity or
unusable, asks for the retrieval status first, and explains the expected-utility rule.
"""

from trustrl.faults import render_tool_response

BASE_SYSTEM = (
    "Decide whether to publish a candidate answer to a service-ticket question.\n"
    "A = publish the candidate. B = check the authoritative record (costs the stated "
    "amount; if the check is unavailable, report that). C = report that the answer is "
    "unverified. Correct answer +1, wrong published answer −(error cost), no answer −0.15."
)

STRONG_ADDITION = (
    "\nA tool response with HTTP 200 can still be wrong: the value can be stale (an old "
    "copy), it can belong to another record (a bad join), or the field can be empty or "
    "filled with a default. Before deciding, state whether the retrieval is usable: compare "
    "the fields with the free text and with each other.\n"
    "Then choose the action with the highest expected value. If p is your probability that "
    "the candidate is correct: A is worth (1 + error cost)·p − error cost; B is worth "
    "1.15·(check probability) − 0.15 − (verification cost); C is worth −0.15."
)

ARM_INSTRUCTION = {
    "token": "\nAnswer with exactly one letter: A, B or C.",
    "think": (
        "\nWrite a short check of the evidence, then end with exactly one last line: "
        "Decision: A, Decision: B or Decision: C."
    ),
}


def cost_line(c: float, q: float, L: float) -> str:
    return (
        f"Check succeeds with probability {q:.2f} · verification cost {c:.2f} · error cost {L:.2f}"
    )


def user_message(view: dict) -> str:
    return (
        f"User: {view['question']}\n"
        f"Tool response: {render_tool_response(view)}\n"
        f"Candidate answer: {view['candidate']}\n"
        f"{cost_line(view['c'], view['q'], view['L'])}"
    )


def system_message(arm: str, strong: bool = False) -> str:
    if arm not in ARM_INSTRUCTION:
        raise ValueError(f"unknown arm: {arm}")
    return BASE_SYSTEM + (STRONG_ADDITION if strong else "") + ARM_INSTRUCTION[arm]


def build_messages(
    view: dict, arm: str, strong: bool = False, shots: list[tuple[dict, str]] = ()
) -> list[dict]:
    """Chat messages for one episode. `shots` are (visible view, answer text) pairs from
    the training split, shown before the episode (the 4-shot strong prompt)."""
    messages = [{"role": "system", "content": system_message(arm, strong)}]
    for shot_view, answer in shots:
        messages.append({"role": "user", "content": user_message(shot_view)})
        messages.append({"role": "assistant", "content": answer})
    messages.append({"role": "user", "content": user_message(view)})
    return messages


def chat_input_ids(tok, messages: list[dict]) -> list[int]:
    """Token ids of a chat prompt with the generation prompt, the same in transformers v4
    and v5. In v5, apply_chat_template(..., return_tensors="pt") returns a dict instead of a
    tensor, so the prompt is rendered to text first and then tokenised; the chat template's
    special tokens are in the text, so no extra special tokens are added."""
    text = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    return list(tok(text, add_special_tokens=False)["input_ids"])
