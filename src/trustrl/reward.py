"""Reward table and expected utility for the trust / verify / abstain decision.

A = trust: publish the candidate answer.
B = verify: pay `cost`, read the authoritative record; the check succeeds with
    probability `q` and then the canonical answer is published, otherwise the
    system abstains.
C = abstain: report that the answer cannot be verified.
"""

ABSTAIN_COST = 0.15
INVALID_EXTRA = 0.25
ACTIONS = ("A", "B", "C")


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
