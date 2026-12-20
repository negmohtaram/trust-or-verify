import math

import pytest

from trustrl.reward import ABSTAIN_COST, bayes_action
from trustrl.toy_bandit import (
    AMBIGUOUS,
    BROKEN_CHEAP_CHECK,
    CLEAN,
    REWARD_SCALE,
    Context,
    advantages,
    episode_rewards,
    logit_gradient,
    policy_utility,
    softmax,
    train,
)


def test_ambiguous_context_matches_the_design_numbers():
    # DESIGN §15 change 6: EU(A) = 0, EU(B) = 0.2125, Bayes action B.
    assert bayes_action(AMBIGUOUS.p, AMBIGUOUS.q, AMBIGUOUS.c, AMBIGUOUS.L) == "B"
    assert policy_utility(AMBIGUOUS, [1, 0, 0]) == pytest.approx(0.0)
    assert policy_utility(AMBIGUOUS, [0, 1, 0]) == pytest.approx(0.2125)
    assert episode_rewards(AMBIGUOUS, correct=False) == pytest.approx(
        {"A": -4, "B": 0.2125, "C": -ABSTAIN_COST}
    )


def test_zero_variance_group_gives_no_update():
    for method in ("grpo", "dr_grpo"):
        assert advantages([0.3] * 8, method) == [0.0] * 8


def test_std_scaling_erases_the_size_of_the_stakes():
    small = [0.0, 0.0, 0.0, 0.01]  # saving a tiny cost
    large = [0.0, 0.0, 0.0, 5.0]  # avoiding a large error
    g_small, g_large = advantages(small, "grpo"), advantages(large, "grpo")
    assert g_small == pytest.approx(g_large, rel=0.03)  # same update, 500x different stakes
    d_small, d_large = advantages(small, "dr_grpo"), advantages(large, "dr_grpo")
    assert [b / a for a, b in zip(d_small, d_large, strict=True)] == pytest.approx([500] * 4)


def test_gradient_matches_finite_differences():
    logits, acts, adv, ref, beta = (
        [0.2, -0.1, 0.4],
        [0, 2, 2, 1],
        [0.5, -0.2, 0.1, 0.3],
        [0.5, 0.3, 0.2],
        0.05,
    )

    def objective(z):
        p = softmax(z)
        pg = sum(A * math.log(p[a]) for a, A in zip(acts, adv, strict=True)) / len(acts)
        return pg - beta * sum(pi * math.log(pi / r) for pi, r in zip(p, ref, strict=True))

    g = logit_gradient(softmax(logits), acts, adv, ref, beta)
    h = 1e-6
    for k in range(3):
        up = list(logits)
        up[k] += h
        down = list(logits)
        down[k] -= h
        assert g[k] == pytest.approx((objective(up) - objective(down)) / (2 * h), abs=1e-6)


def test_dr_grpo_reaches_the_bayes_action_in_every_context():
    final = train([AMBIGUOUS, CLEAN, BROKEN_CHEAP_CHECK], "dr_grpo")
    for ctx, best in ((AMBIGUOUS, 1), (CLEAN, 0), (BROKEN_CHEAP_CHECK, 1)):
        assert final[ctx.name][best] > 0.9, ctx.name


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_plain_grpo_learns_to_trust_where_verify_is_best(seed):
    # 80% of groups say "A was best", 20% say "A was a disaster"; after std scaling both
    # push with about the same force, so frequency wins and the policy trusts (EU 0, not 0.2125).
    final = train([AMBIGUOUS], "grpo", seed=seed)["ambiguous_80_20"]
    assert final[0] > 0.9
    dr = train([AMBIGUOUS], "dr_grpo", seed=seed)["ambiguous_80_20"]
    assert policy_utility(AMBIGUOUS, dr) > policy_utility(AMBIGUOUS, final) + 0.15


def test_kl_pulls_dr_grpo_toward_the_reference_at_the_training_scale():
    # With rewards divided by 8 and beta 0.02, the regularised optimum is
    # pi(a) proportional to ref(a) * exp(EU(a) / (8 * 0.02)): verify about 0.73, not 1.
    eu = [0.0, 0.2125, -0.15]
    w = [math.exp(x / (REWARD_SCALE * 0.02)) for x in eu]
    target_b = w[1] / sum(w)
    assert target_b == pytest.approx(0.73, abs=0.01)
    final = train([AMBIGUOUS], "dr_grpo", beta=0.02, steps=20000)["ambiguous_80_20"]
    assert final[1] == pytest.approx(target_b, abs=0.08)


def test_toy_is_deterministic():
    ctx = Context("x", p=0.6, q=0.75, c=0.1, L=1)
    assert train([ctx], "dr_grpo", steps=200) == train([ctx], "dr_grpo", steps=200)
