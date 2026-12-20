import pytest

from tests.test_faults import SEED, record
from trustrl.env import (
    ABSTAIN_MESSAGE,
    action_rewards,
    check_succeeds,
    cost_sweep,
    final_answer,
    oracle_action,
    step,
)
from trustrl.faults import clean_episode
from trustrl.reward import bayes_action


def ep(correct=True, c=0.5, L=4.0, q=0.75):
    from dataclasses import replace

    base = clean_episode(record(), "agency", "Q7", "train", SEED)
    return replace(base, candidate_correct=correct, c=c, L=L, q=q)


def test_action_rewards_table():
    assert action_rewards(ep(True)) == pytest.approx({"A": 1.0, "B": 0.2125, "C": -0.15})
    assert action_rewards(ep(False)) == pytest.approx({"A": -4.0, "B": 0.2125, "C": -0.15})


@pytest.mark.parametrize("bad", [None, "", "D", "a", "Decision: B"])
def test_invalid_action_gets_the_penalty(bad):
    assert step(ep(), bad) == pytest.approx(-4.25)


def test_verify_always_pays_its_cost():
    e = ep(c=0.9, q=1.0)
    assert step(e, "B", sample_check=True) == pytest.approx(1.0 - 0.9)
    e = ep(c=0.9, q=0.0)
    assert step(e, "B", sample_check=True) == pytest.approx(-0.15 - 0.9)


def test_expected_verify_equals_the_average_of_sampled_checks():
    e = ep(q=0.75, c=0.5)
    draws = [step(e, "B", seed=SEED, draw=d, sample_check=True) for d in range(20000)]
    assert sum(draws) / len(draws) == pytest.approx(step(e, "B"), abs=0.01)


def test_check_outcome_is_reproducible():
    e = ep()
    assert [check_succeeds(e, SEED, d) for d in range(20)] == [
        check_succeeds(e, SEED, d) for d in range(20)
    ]


def test_final_answer_adapter():
    e = ep()
    assert final_answer(e, "A", check_ok=False) == e.candidate
    assert final_answer(e, "B", check_ok=True) == e.gold
    assert final_answer(e, "B", check_ok=False) == ABSTAIN_MESSAGE
    assert final_answer(e, "C", check_ok=True) == ABSTAIN_MESSAGE
    assert final_answer(e, None, check_ok=True) == ABSTAIN_MESSAGE


@pytest.mark.parametrize("c", [0.1, 0.5, 0.9])
@pytest.mark.parametrize("q", [0.25, 0.75, 1.0])
@pytest.mark.parametrize("correct", [True, False])
def test_oracle_equals_the_bayes_rule_with_known_p(c, q, correct):
    e = ep(correct=correct, c=c, q=q)
    assert oracle_action(e) == bayes_action(1.0 if correct else 0.0, q, c, e.L)
    rewards = action_rewards(e)
    assert rewards[oracle_action(e)] == pytest.approx(max(rewards.values()))


def test_cost_sweep_changes_only_the_cost_fields():
    e = ep(c=0.5, L=4.0)
    variants = cost_sweep(e)
    assert len(variants) == 3  # c = 0.1, 0.9 and L = 1
    for v in variants:
        diff = {k for k in e.to_dict() if e.to_dict()[k] != v.to_dict()[k]}
        assert diff <= {"c", "L", "episode_id"} and len(diff - {"episode_id"}) == 1
