"""Toy GRPO vs Dr. GRPO on a synthetic trust/verify/abstain bandit (pure Python, CPU).

Why this exists: before spending GPU hours, check on a problem with a known answer that the
training loss reaches the Bayes action, and see what per-group standard-deviation scaling
(plain GRPO) does to the stakes.

A context is what the policy can see. Behind one context there can be several hidden
episodes: with probability p the candidate is correct. The policy is a table of three logits
per context (A trust, B verify, C abstain). One training step, for every context:

1. draw one hidden episode (correct with probability p),
2. sample G actions from the policy for that same episode (one group = one prompt),
3. reward each action: A realised from the hidden bit (+1 or -L), B its expected value,
   C the abstain cost; then divide by the fixed training scale,
4. turn the group's rewards into advantages (GRPO: subtract the mean and divide by the
   group's std; Dr. GRPO: subtract the mean only),
5. take one policy-gradient step on that context's logits.

With one token per completion, Dr. GRPO's other change (no division by the completion
length) does not matter here; it matters for the think arm.

    python -m trustrl.toy_bandit
"""

import json
import math
import random
from dataclasses import dataclass

from trustrl.reward import ABSTAIN_COST, ACTIONS, bayes_action, expected_utility

REWARD_SCALE = 8.0  # the same fixed constant as training (DESIGN §5)
STD_EPS = 1e-4  # added to the group std, as the TRL trainer does


@dataclass(frozen=True)
class Context:
    name: str
    p: float  # P(candidate correct | what the policy sees)
    q: float
    c: float
    L: float


def softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    ex = [math.exp(x - m) for x in logits]
    s = sum(ex)
    return [x / s for x in ex]


def episode_rewards(ctx: Context, correct: bool) -> dict[str, float]:
    """Raw reward of every action in one hidden episode (B as its expected value)."""
    return {
        "A": 1.0 if correct else -ctx.L,
        "B": ctx.q - ABSTAIN_COST * (1 - ctx.q) - ctx.c,
        "C": -ABSTAIN_COST,
    }


def advantages(rewards: list[float], method: str) -> list[float]:
    """Group-relative advantages.

    grpo:    (r_i - mean) / (std + eps), std with n - 1 (as torch.std does)
    dr_grpo: r_i - mean
    A group where every reward is equal gives all zeros under both methods."""
    n = len(rewards)
    mean = sum(rewards) / n
    centred = [r - mean for r in rewards]
    if method == "dr_grpo":
        return centred
    if method == "grpo":
        std = math.sqrt(sum(x * x for x in centred) / (n - 1)) if n > 1 else 0.0
        return [x / (std + STD_EPS) for x in centred]
    raise ValueError(f"unknown method {method!r}")


def logit_gradient(
    probs: list[float], actions: list[int], adv: list[float], ref: list[float], beta: float
) -> list[float]:
    """Gradient of J = mean_i adv_i * log pi(a_i) - beta * KL(pi || ref) w.r.t. the logits.

    d log pi(a) / d logit_k = [k == a] - pi_k
    d KL / d logit_k        = pi_k * (log(pi_k / ref_k) - KL)"""
    g = [0.0, 0.0, 0.0]
    for a, A in zip(actions, adv, strict=True):
        for k in range(3):
            g[k] += A * ((1.0 if k == a else 0.0) - probs[k])
    g = [x / len(actions) for x in g]
    if beta:
        kl = sum(p * math.log(p / r) for p, r in zip(probs, ref, strict=True))
        g = [gk - beta * p * (math.log(p / r) - kl) for gk, p, r in zip(g, probs, ref, strict=True)]
    return g


def train(
    contexts: list[Context],
    method: str,
    steps: int = 3000,
    group: int = 8,
    lr: float = 0.5,
    beta: float = 0.0,
    seed: int = 17,
) -> dict[str, list[float]]:
    """Train one logit table per context; returns the final action probabilities."""
    rng = random.Random(f"{seed}:{method}")
    logits = {ctx.name: [0.0, 0.0, 0.0] for ctx in contexts}
    ref = [1 / 3] * 3
    for _ in range(steps):
        for ctx in contexts:
            probs = softmax(logits[ctx.name])
            correct = rng.random() < ctx.p
            table = episode_rewards(ctx, correct)
            acts = rng.choices(range(3), weights=probs, k=group)
            rewards = [table[ACTIONS[a]] / REWARD_SCALE for a in acts]
            g = logit_gradient(probs, acts, advantages(rewards, method), ref, beta)
            logits[ctx.name] = [x + lr * gk for x, gk in zip(logits[ctx.name], g, strict=True)]
    return {name: softmax(v) for name, v in logits.items()}


def policy_utility(ctx: Context, probs: list[float]) -> float:
    eu = expected_utility(ctx.p, ctx.q, ctx.c, ctx.L)
    return sum(p * eu[a] for p, a in zip(probs, ACTIONS, strict=True))


# The 80/20 case from DESIGN §15 change 6: the policy cannot tell the 80% correct episodes
# from the 20% wrong ones. EU(A) = 0, EU(B) = 0.2125, EU(C) = -0.15, so verify is best.
AMBIGUOUS = Context("ambiguous_80_20", p=0.8, q=0.75, c=0.5, L=4)
# Two easy contexts, so the toy also shows both methods agree when one action dominates.
CLEAN = Context("clean", p=1.0, q=0.75, c=0.5, L=4)
BROKEN_CHEAP_CHECK = Context("broken_cheap_check", p=0.0, q=1.0, c=0.1, L=4)
CONTEXTS = [AMBIGUOUS, CLEAN, BROKEN_CHEAP_CHECK]


def report(contexts: list[Context] = CONTEXTS, **kw) -> dict:
    out = {}
    for method in ("dr_grpo", "grpo"):
        final = train(contexts, method, **kw)
        out[method] = {
            ctx.name: {
                "probs": dict(zip(ACTIONS, (round(x, 3) for x in final[ctx.name]), strict=True)),
                "utility": round(policy_utility(ctx, final[ctx.name]), 4),
            }
            for ctx in contexts
        }
    out["bayes"] = {
        ctx.name: {
            "action": bayes_action(ctx.p, ctx.q, ctx.c, ctx.L),
            "utility": round(max(expected_utility(ctx.p, ctx.q, ctx.c, ctx.L).values()), 4),
        }
        for ctx in contexts
    }
    return out


if __name__ == "__main__":
    print(json.dumps(report(), indent=1))
