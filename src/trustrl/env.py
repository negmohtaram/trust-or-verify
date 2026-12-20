"""The decision environment: one step, three actions, known rewards for every action.

The policy sees only the visible part of an episode. The environment uses the hidden
correctness bit to score the chosen action, and can give the reward of every action
(the counterfactual table) for the full-information baseline and for analysis.
"""

from dataclasses import replace

from trustrl.faults import COSTS_C, COSTS_L, Episode, rng_for
from trustrl.reward import ABSTAIN_COST, ACTIONS, INVALID_EXTRA, expected_verify_reward, reward

ABSTAIN_MESSAGE = "I could not verify this answer."


def check_succeeds(episode: Episode, seed: int, draw: int = 0) -> bool:
    """Whether the authoritative check works this time (probability q), seeded per episode
    and per draw, so a rerun gives the same outcome."""
    return rng_for(seed, episode.episode_id, "check", draw).random() < episode.q


def action_rewards(episode: Episode) -> dict[str, float]:
    """Reward of every action, with the expected value for B (used in training and in the
    primary evaluation, DESIGN §5 and §8.3)."""
    return {
        "A": 1.0 if episode.candidate_correct else -episode.L,
        "B": expected_verify_reward(episode.q, episode.c),
        "C": -ABSTAIN_COST,
    }


def invalid_reward(episode: Episode) -> float:
    return -episode.L - INVALID_EXTRA


def step(
    episode: Episode, action: str | None, seed: int = 0, draw: int = 0, sample_check: bool = False
) -> float:
    """Reward of one chosen action. `None` or anything outside A/B/C is invalid.

    sample_check=False uses the expected reward of B (training, primary metric);
    True flips the seeded coin for the check (secondary, realised outcome)."""
    if action not in ACTIONS:
        return invalid_reward(episode)
    if action == "B" and sample_check:
        ok = check_succeeds(episode, seed, draw)
        return reward("B", episode.candidate_correct, ok, episode.c, episode.L)
    return action_rewards(episode)[action]


def final_answer(episode: Episode, action: str | None, check_ok: bool) -> str:
    """The deterministic adapter: what the user would be told.

    A: the candidate. B: the answer from the authoritative record if the check works,
    otherwise the abstain message. C and invalid output: the abstain message."""
    if action == "A":
        return episode.candidate
    if action == "B" and check_ok:
        return episode.gold
    return ABSTAIN_MESSAGE


def oracle_action(episode: Episode) -> str:
    """Upper bound (not deployable): uses the hidden correctness bit."""
    if episode.candidate_correct:
        return "A"
    return "B" if episode.c < 1.15 * episode.q else "C"


def cost_sweep(episode: Episode) -> list[Episode]:
    """Cost-sweep variants for H5 (DESIGN §8.3): the same episode with only c changed
    (at its own L and q) or only L changed (at its own c and q). The source episode
    itself is not repeated."""
    out = []
    for c in COSTS_C:
        if c != episode.c:
            out.append(replace(episode, c=c, episode_id=f"{episode.episode_id}~c{c}"))
    for L in COSTS_L:
        if L != episode.L:
            out.append(replace(episode, L=L, episode_id=f"{episode.episode_id}~L{L:g}"))
    return out
