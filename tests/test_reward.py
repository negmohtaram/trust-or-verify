import itertools
import random

import pytest

from trustrl.reward import (
    ABSTAIN_COST,
    bayes_action,
    canonical,
    expected_utility,
    expected_verify_reward,
    is_correct,
    reward,
    shuffle_group_rewards,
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


# --- answer matching -----------------------------------------------------------------


@pytest.mark.parametrize(
    "candidate, gold",
    [
        ("Department of Transportation", "DOT"),
        ("DOT", "DOT"),
        ("the department of transportation", "DOT"),
        ("NYC Parks", "DPR"),
        ("Police Department", "NYPD"),
    ],
)
def test_agency_aliases_match(candidate, gold):
    assert is_correct(candidate, gold, "agency")


@pytest.mark.parametrize(
    "candidate, gold, qtype",
    [
        ("Department of Sanitation", "DOT", "agency"),  # wrong entity
        ("Transportation Department", "DOT", "agency"),  # not in the alias table
        ("Department of Transportation and Parks", "DOT", "agency"),  # no substring match
        ("2024-09-12", "2024-09-13", "closed_date"),  # wrong date
        ("2024-09-13", "2024-09-13T22:10:33.000", "closed_date"),  # date part matches
        ("Street Condition", "Sidewalk Condition", "problem"),  # wrong field value
    ],
)
def test_wrong_values_never_match(candidate, gold, qtype):
    expected = candidate[:10] == gold[:10] and qtype == "closed_date"
    assert is_correct(candidate, gold, qtype) is expected


def test_dates_match_across_formats():
    assert canonical("09/13/2024", "closed_date") == "2024-09-13"
    assert canonical("2024-09-13T22:10:33.000", "closed_date") == "2024-09-13"
    assert canonical("2024-02-30", "closed_date") is None  # not a real date


def test_status_and_problem_are_normalised():
    assert is_correct(" Yes ", "yes", "status")
    assert not is_correct("closed", "yes", "status")  # only yes/no are valid
    assert is_correct("street  condition", "Street Condition", "problem")


@pytest.mark.parametrize("missing", [None, "", "   "])
@pytest.mark.parametrize("qtype", ["agency", "status", "closed_date", "problem"])
def test_missing_value_is_never_correct(missing, qtype):
    assert canonical(missing, qtype) is None
    assert not is_correct(missing, missing, qtype)


# --- shuffled-reward control and the estimator case (G4) -------------------------------


GROUP_ACTIONS = ["A", "A", "A", "B", "B", "B", "B", "C"]
GROUP_REWARDS = [-4.0, -4.0, -4.0, 0.6125, 0.6125, 0.6125, 0.6125, -0.15]


def test_shuffle_keeps_the_group_values_and_invalid_penalties():
    rewards = GROUP_REWARDS + [-4.25]
    valid = [True] * 8 + [False]
    for seed in range(50):
        out = shuffle_group_rewards(rewards, valid, seed)
        assert sorted(out[:8]) == sorted(rewards[:8])
        assert out[8] == -4.25  # invalid keeps its real penalty


def test_shuffle_breaks_the_action_reward_link():
    mean = sum(GROUP_REWARDS) / 8
    per_action = {"A": [], "B": [], "C": []}
    for seed in range(4000):
        out = shuffle_group_rewards(GROUP_REWARDS, [True] * 8, seed)
        for a, r in zip(GROUP_ACTIONS, out, strict=True):
            per_action[a].append(r)
    for values in per_action.values():  # every action now averages the group mean
        assert sum(values) / len(values) == pytest.approx(mean, abs=0.05)


def test_shuffle_is_reproducible_from_its_seed():
    a = shuffle_group_rewards(GROUP_REWARDS, [True] * 8, 17)
    assert a == shuffle_group_rewards(GROUP_REWARDS, [True] * 8, 17)


def test_estimator_on_an_80_20_context_picks_verify_where_hindsight_labels_pick_trust():
    """DESIGN v3 change 6: 10 look-alike episodes, 8 correct. The estimator's target p is
    the mean of its Yes/No labels; hindsight labels are the per-episode best actions."""
    bits = [1] * 8 + [0] * 2
    p = sum(bits) / len(bits)
    assert p == pytest.approx(0.8)
    assert bayes_action(p, Q, C, L) == "B"
    hindsight = ["A" if b else "B" for b in bits]
    majority = max(set(hindsight), key=hindsight.count)
    assert majority == "A"
    eu = expected_utility(p, Q, C, L)
    assert eu["A"] == pytest.approx(0.0) and eu["B"] == pytest.approx(0.2125)
