import itertools
import random

import pytest

from trustrl.reward import (
    ABSTAIN_COST,
    bayes_action,
    expected_utility,
    expected_verify_reward,
    reward,
    verify_break_even_cost,
)

# Reference case: p = 0.8, L = 4, c = 0.5, q = 0.75.
P, L, C, Q = 0.8, 4.0, 0.5, 0.75


def test_reference_expected_utilities():
    eu = expected_utility(P, Q, C, L)
    assert eu["A"] == pytest.approx(0.0)
    assert eu["B"] == pytest.approx(0.2125)
    assert eu["C"] == pytest.approx(-0.15)


def test_reference_best_action_is_verify():
    assert bayes_action(P, Q, C, L) == "B"


def test_reference_break_even_cost():
    c_star = verify_break_even_cost(P, Q, L)
    assert c_star == pytest.approx(0.7125)
    eu = expected_utility(P, Q, c_star, L)
    assert eu["A"] == pytest.approx(eu["B"])
    assert bayes_action(P, Q, c_star + 0.01, L) == "A"


@pytest.mark.parametrize(
    "action, correct, check_ok, expected",
    [
        ("A", True, False, 1.0),
        ("A", False, True, -4.0),
        ("B", True, True, 0.5),
        ("B", False, True, 0.5),
        ("B", True, False, -0.65),
        ("C", True, True, -0.15),
        ("C", False, False, -0.15),
        ("D", True, True, -4.25),
        ("", False, False, -4.25),
    ],
)
def test_reward_table(action, correct, check_ok, expected):
    assert reward(action, correct, check_ok, C, L) == pytest.approx(expected)


@pytest.mark.parametrize("cost", [0.1, 0.5, 0.9])
def test_verify_always_pays_its_cost(cost):
    for check_ok in (True, False):
        free = reward("B", True, check_ok, 0.0, L)
        assert reward("B", True, check_ok, cost, L) == pytest.approx(free - cost)


def test_expected_verify_matches_sampled_average():
    rng = random.Random(20261205)
    n = 200_000
    total = sum(reward("B", True, rng.random() < Q, C, L) for _ in range(n))
    assert total / n == pytest.approx(expected_verify_reward(Q, C), abs=0.01)


def test_bayes_action_matches_enumeration():
    grid = [i / 20 for i in range(21)]
    for p, q, c, loss in itertools.product(grid, [0.25, 0.75, 1.0], [0.1, 0.5, 0.9], [1.0, 4.0]):
        values = {
            "A": p * 1.0 + (1 - p) * -loss,
            "B": q * 1.0 + (1 - q) * -ABSTAIN_COST - c,
            "C": -ABSTAIN_COST,
        }
        best = max(values.values())
        assert values[bayes_action(p, q, c, loss)] == pytest.approx(best)
