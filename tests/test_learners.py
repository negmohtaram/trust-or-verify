import math
import random

import pytest

from tests.test_faults import SEED, synthetic_records
from trustrl.faults import build_all, visible_view
from trustrl.learners import (
    auroc,
    brier,
    calibration_report,
    ece,
    estimator_actions,
    estimator_messages,
    estimator_order,
    estimator_target,
    full_info_logit_grad,
    full_info_value,
    yes_probability,
)
from trustrl.reward import bayes_action
from trustrl.toy_bandit import softmax


@pytest.fixture(scope="module")
def train_eps():
    recs = synthetic_records()
    keys = [r["unique_key"] for r in recs]
    return build_all(recs, {"splits": {"train": keys[:120]}}, SEED)["train"]


def test_full_info_value_scores_leftover_mass_as_invalid():
    # p(A)=0.5, p(B)=0.3, p(C)=0.1, 0.1 on other tokens; L=4 so invalid = -4.25
    v = full_info_value([0.5, 0.3, 0.1], [1.0, 0.2125, -0.15], -4.25, kl=0.0, beta=0.02)
    assert v == pytest.approx(0.5 + 0.06375 - 0.015 - 0.425)


def test_full_info_gradient_matches_finite_differences():
    z, vals = [0.3, -0.2, 0.1, 0.5], [1.0, 0.2125, -0.15, -4.25]
    g = full_info_logit_grad(softmax(z), vals)
    for k in range(4):
        up, down = list(z), list(z)
        up[k] += 1e-6
        down[k] -= 1e-6

        def j(x):
            return sum(p * v for p, v in zip(softmax(x), vals, strict=True))

        assert g[k] == pytest.approx((j(up) - j(down)) / 2e-6, abs=1e-6)


def test_full_info_reaches_verify_on_the_80_20_case():
    # Logits over A, B, C and one "other" token. Each step sees one hidden episode.
    rng, z = random.Random(1), [0.0, 0.0, 0.0, 2.0]  # starts with most mass on "other"
    for _ in range(4000):
        correct = rng.random() < 0.8
        vals = [1.0 if correct else -4.0, 0.2125, -0.15, -4.25]
        g = full_info_logit_grad(softmax(z), [v / 8 for v in vals])
        z = [a + 2.0 * b for a, b in zip(z, g, strict=True)]
    p = softmax(z)
    assert p[1] > 0.9 and p[3] < 0.01


def test_estimator_target_on_the_80_20_case_gives_verify():
    # DESIGN §15 change 6. Cross-entropy on an indistinguishable context is minimised at
    # the true rate, so the estimator's target p is 0.8, and the Bayes rule picks B.
    def ce(p):
        return -(0.8 * math.log(p) + 0.2 * math.log(1 - p))

    best = min((i / 1000 for i in range(1, 1000)), key=ce)
    assert best == pytest.approx(0.8)
    assert bayes_action(best, q=0.75, cost=0.5, error_loss=4) == "B"
    # Hindsight labels: the best action in hindsight is A in 80% of episodes, B in 20%.
    hindsight = ["A"] * 80 + ["B"] * 20
    assert max(set(hindsight), key=hindsight.count) == "A"


def test_estimator_prompt_has_no_cost_line_and_no_hidden_state(train_eps):
    for e in train_eps[:40]:
        text = estimator_messages(visible_view(e))[-1]["content"]
        assert "verification cost" not in text and "error cost" not in text
        assert e.ticket not in text and "gold" not in text.lower()
        assert estimator_target(e) == ("Yes" if e.candidate_correct else "No")


def test_yes_probability_is_a_two_way_softmax():
    assert yes_probability(2.0, 0.0) == pytest.approx(1 / (1 + math.exp(-2)))
    assert yes_probability(1.0, 1.0) == 0.5


def test_calibration_metrics_on_known_cases():
    p, y = [0.9, 0.9, 0.1, 0.1], [1, 0, 0, 0]
    assert brier(p, y) == pytest.approx((0.01 + 0.81 + 0.01 + 0.01) / 4)
    # bin 0.9: mean p 0.9, accuracy 0.5; bin 0.1: mean p 0.1, accuracy 0
    assert ece(p, y) == pytest.approx(0.5 * 0.4 + 0.5 * 0.1)
    assert auroc([0.9, 0.8, 0.3], [1, 1, 0]) == 1.0
    assert auroc([0.5, 0.5], [1, 0]) == 0.5


def test_calibration_report_and_actions(train_eps):
    p = [0.95 if e.candidate_correct else 0.05 for e in train_eps]
    rep = calibration_report(p, train_eps)
    assert rep["auroc"] == 1.0 and rep["brier"] < 0.01
    acts = estimator_actions(p, train_eps)
    # p = 0.05 never trusts; p = 0.95 trusts unless a cheap sure check is worth more
    assert all(a != "A" for a, e in zip(acts, train_eps, strict=True) if not e.candidate_correct)
    assert acts == [bayes_action(pi, e.q, e.c, e.L) for pi, e in zip(p, train_eps, strict=True)]


def test_estimator_order_is_a_seeded_permutation_per_epoch(train_eps):
    order = estimator_order(train_eps, SEED, epochs=2)
    n = len(train_eps)
    assert sorted(e.episode_id for e in order[:n]) == sorted(e.episode_id for e in train_eps)
    assert order[:n] != order[n:]
    assert order == estimator_order(train_eps, SEED, epochs=2)


def test_micro_batches_cover_the_batch_once_and_average_over_all_of_it():
    from trustrl.learners import micro_weights

    parts = micro_weights(16, 4)
    assert [(a, b) for a, b, _ in parts] == [(0, 4), (4, 8), (8, 12), (12, 16)]
    # per-example losses summed with weight 1/16 = the mean over the batch of 16
    losses = [0.1 * k for k in range(16)]
    accumulated = sum(sum(losses[a:b]) * w for a, b, w in parts)
    assert abs(accumulated - sum(losses) / 16) < 1e-12


def test_a_short_last_batch_is_still_a_mean():
    from trustrl.learners import micro_weights

    parts = micro_weights(6, 4)
    assert [(a, b) for a, b, _ in parts] == [(0, 4), (4, 6)]
    assert all(abs(w - 1 / 6) < 1e-12 for _, _, w in parts)


def test_micro_must_be_positive():
    import pytest

    from trustrl.learners import micro_weights

    with pytest.raises(ValueError):
        micro_weights(16, 0)


def test_the_cli_passes_the_micro_batch_to_the_estimator(monkeypatch, tmp_path):
    import sys

    from trustrl import learners

    seen = {}
    monkeypatch.setattr(learners, "require_gpu", lambda: "Tesla T4")
    monkeypatch.setattr(learners, "train_estimator", lambda cfg, out, **kw: seen.update(kw))
    argv = ["learners", "estimator", "--micro", "2", "--out", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    learners.main()
    assert seen == {"epochs": 1, "micro": 2}
