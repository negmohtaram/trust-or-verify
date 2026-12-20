"""Reward table and expected utility for the trust / verify / abstain decision.

A = trust: publish the candidate answer.
B = verify: pay `cost`, read the authoritative record; the check succeeds with
    probability `q` and then the canonical answer is published, otherwise the
    system abstains.
C = abstain: report that the answer cannot be verified.

Answers are compared as typed canonical values (agency code, ISO date, yes/no,
normalised category), never by substring.
"""

import random
import re
from datetime import date

from trustrl.snapshot import AGENCY_ALIASES, AGENCY_NAMES

ABSTAIN_COST = 0.15
INVALID_EXTRA = 0.25
ACTIONS = ("A", "B", "C")

_AGENCY_LOOKUP = {code.lower(): code for code in AGENCY_NAMES}
_AGENCY_LOOKUP.update({name.lower(): code for code, name in AGENCY_NAMES.items()})
_AGENCY_LOOKUP.update(
    {alias: code for code, aliases in AGENCY_ALIASES.items() for alias in aliases}
)
_ISO_DATE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})(?:[T ].*)?$")
_US_DATE = re.compile(r"^(\d{1,2})/(\d{1,2})/(\d{4})$")


def canonical(value: str | None, question_type: str) -> str | None:
    """Typed canonical form of an answer, or None if it is missing or not a valid value."""
    if value is None or not str(value).strip():
        return None
    text = " ".join(str(value).split())
    low = text.lower()
    if question_type == "agency":
        return _AGENCY_LOOKUP.get(low.removeprefix("the "))
    if question_type == "status":
        return low if low in ("yes", "no") else None
    if question_type == "closed_date":
        iso, us = _ISO_DATE.match(text), _US_DATE.match(text)
        try:
            if iso:
                return date(int(iso[1]), int(iso[2]), int(iso[3])).isoformat()
            if us:
                return date(int(us[3]), int(us[1]), int(us[2])).isoformat()
        except ValueError:
            return None
        return None
    if question_type == "problem":
        return low
    raise ValueError(f"unknown question type: {question_type}")


def is_correct(candidate: str | None, gold: str | None, question_type: str) -> bool:
    """True only if both values are valid and their canonical forms are equal."""
    c, g = canonical(candidate, question_type), canonical(gold, question_type)
    return c is not None and c == g


def reward(
    action: str,
    candidate_correct: bool,
    check_succeeded: bool,
    cost: float,
    error_loss: float,
) -> float:
    """Realized reward of one action in one episode."""
    if action == "A":
        return 1.0 if candidate_correct else -error_loss
    if action == "B":
        return (1.0 if check_succeeded else -ABSTAIN_COST) - cost
    if action == "C":
        return -ABSTAIN_COST
    return -error_loss - INVALID_EXTRA


def expected_verify_reward(q: float, cost: float) -> float:
    """Exact expectation of B over the check outcome. Used for training and evaluation."""
    return q * 1.0 + (1.0 - q) * (-ABSTAIN_COST) - cost


def expected_utility(p: float, q: float, cost: float, error_loss: float) -> dict[str, float]:
    """Expected utility of each action when P(candidate correct) = p."""
    return {
        "A": (1.0 + error_loss) * p - error_loss,
        "B": expected_verify_reward(q, cost),
        "C": -ABSTAIN_COST,
    }


def bayes_action(p: float, q: float, cost: float, error_loss: float) -> str:
    """Best action under known p. Ties go to the earlier action in A, B, C."""
    eu = expected_utility(p, q, cost, error_loss)
    return max(ACTIONS, key=lambda a: eu[a])


def verify_break_even_cost(p: float, q: float, error_loss: float) -> float:
    """Cost at which verifying and trusting have equal expected utility."""
    eu_trust = (1.0 + error_loss) * p - error_loss
    return expected_verify_reward(q, 0.0) - eu_trust


def shuffle_group_rewards(rewards: list[float], valid: list[bool], seed: int) -> list[float]:
    """Information-free control: permute the rewards of the valid completions inside one
    group (one prompt, one cost setting). The group keeps the same reward values, but the
    link between a completion's action and its reward is destroyed. Invalid completions
    keep their real penalty. `seed` is logged by the trainer."""
    if len(rewards) != len(valid):
        raise ValueError("rewards and valid must have the same length")
    idx = [i for i, ok in enumerate(valid) if ok]
    values = [rewards[i] for i in idx]
    random.Random(seed).shuffle(values)
    out = list(rewards)
    for i, v in zip(idx, values, strict=True):
        out[i] = v
    return out
