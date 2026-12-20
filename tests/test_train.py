import json
import random
from dataclasses import dataclass

import pytest

from tests.test_faults import SEED, synthetic_records
from trustrl.env import action_rewards, invalid_reward
from trustrl.faults import build_all
from trustrl.train import (
    REWARD_SCALE,
    RunConfig,
    TrustReward,
    fit_to_trl,
    grpo_config_kwargs,
    parse_completion,
    prompt_stream,
)


@pytest.fixture(scope="module")
def train_eps():
    recs = synthetic_records()
    keys = [r["unique_key"] for r in recs]
    return build_all(recs, {"splits": {"train": keys[:240]}}, SEED)["train"]


def cols_of(rows):
    return {k: [r[k] for r in rows] for k in ("episode_id", "candidate_correct", "c", "L", "q")}


def test_prompt_stream_is_shared_by_every_arm_and_reward(train_eps):
    streams = [
        prompt_stream(train_eps, RunConfig(arm=arm, reward=rw, steps=50), SEED)
        for arm in ("token", "think")
        for rw in ("correct", "shuffled")
    ]
    ids = [[r["episode_id"] for r in s] for s in streams]
    assert len(ids[0]) == 50 * 4
    assert all(x == ids[0] for x in ids)
    assert len(set(ids[0])) == len(ids[0])  # one pass, no repeats while data lasts


def test_prompt_stream_repeats_only_when_steps_exceed_the_data(train_eps):
    rows = prompt_stream(train_eps, RunConfig(steps=200), SEED)  # 800 rows from 480 episodes
    ids = [r["episode_id"] for r in rows]
    n = len(train_eps)
    assert len(ids) == 800 and len(set(ids[:n])) == n
    assert ids[n:] == ids[: 800 - n]  # the second pass starts again from the top


def test_prompt_never_contains_the_reward_columns(train_eps):
    for r in prompt_stream(train_eps, RunConfig(arm="think", steps=30), SEED):
        text = json.dumps(r["prompt"])
        assert "candidate_correct" not in text
        assert r["episode_id"] not in text


@pytest.mark.parametrize(
    "arm,text,ids,expected",
    [
        ("token", "A", [32], "A"),
        ("token", "C", [34], "C"),
        ("token", "B.", [33, 13], None),  # two tokens
        ("token", "Yes", [9454], None),
        ("token", "B", None, "B"),  # no ids passed: exact text
        ("token", " B", None, None),
        ("think", "Fields agree.\nDecision: B", [1] * 20, "B"),
        ("think", "Fields agree.\nDecision: B", [1] * 128, None),  # hit the cap, no end token
        ("think", "Fields agree.\nDecision: B", [1] * 127 + [99], "B"),  # ended with eos
        ("think", "decision: b", [1] * 5, None),
    ],
)
def test_parse_completion(arm, text, ids, expected):
    assert parse_completion(arm, text, ids, eos_id=99) == expected


def call(fn, rows, actions):
    completions = [[{"role": "assistant", "content": a}] for a in actions]
    return fn(prompts=None, completions=completions, **cols_of(rows))


def test_correct_reward_is_the_env_table_divided_by_8(train_eps):
    rows = prompt_stream(train_eps, RunConfig(steps=5), SEED)[:6]
    fn = TrustReward(RunConfig(arm="token"))
    for action in ("A", "B", "C", "x"):
        got = call(fn, rows, [action] * len(rows))
        by_id = {e.episode_id: e for e in train_eps}
        want = [
            (
                action_rewards(by_id[r["episode_id"]])[action]
                if action != "x"
                else invalid_reward(by_id[r["episode_id"]])
            )
            / REWARD_SCALE
            for r in rows
        ]
        assert got == pytest.approx(want)


def grouped(rows, g=8):
    return [r for r in rows for _ in range(g)]


def test_shuffle_keeps_values_per_group_and_invalid_penalties(train_eps, tmp_path):
    rows = grouped(prompt_stream(train_eps, RunConfig(steps=2), SEED)[:4])
    rng = random.Random(3)
    actions = [rng.choice(["A", "B", "C", "A", "zz"]) for _ in rows]
    correct = call(TrustReward(RunConfig(reward="correct")), rows, actions)
    log = tmp_path / "a.jsonl"
    shuffled = call(TrustReward(RunConfig(reward="shuffled"), log_path=log), rows, actions)
    for k in range(4):
        sl = slice(8 * k, 8 * k + 8)
        valid = [a in "ABC" for a in actions[sl]]
        c_vals = sorted(v for v, ok in zip(correct[sl], valid, strict=True) if ok)
        s_vals = sorted(v for v, ok in zip(shuffled[sl], valid, strict=True) if ok)
        assert c_vals == pytest.approx(s_vals)
        for v_c, v_s, ok in zip(correct[sl], shuffled[sl], valid, strict=True):
            if not ok:
                assert v_c == v_s
    assert shuffled != correct
    line = json.loads(log.read_text().splitlines()[0])
    assert line["n"] == 32 and abs(sum(line["mix"].values()) + line["invalid"] - 1) < 0.01


def test_shuffle_is_fixed_by_step_so_a_resumed_run_matches(train_eps):
    rows = grouped(prompt_stream(train_eps, RunConfig(steps=1), SEED)[:4])
    actions = ["A", "B", "C", "B"] * 8
    a, b = TrustReward(RunConfig(reward="shuffled")), TrustReward(RunConfig(reward="shuffled"))
    a.step = b.step = 7
    assert call(a, rows, actions) == call(b, rows, actions)
    b.step = 8
    assert call(a, rows, actions) != call(b, rows, actions)


def test_shuffle_breaks_the_link_between_action_and_reward(train_eps):
    rows = grouped(prompt_stream(train_eps, RunConfig(steps=60), SEED))
    rng = random.Random(5)
    actions = [rng.choice("ABC") for _ in rows]
    for kind, expect_gap in (("correct", True), ("shuffled", False)):
        fn = TrustReward(RunConfig(reward=kind))
        r = call(fn, rows, actions)
        mean = {a: sum(x for x, y in zip(r, actions, strict=True) if y == a) for a in "ABC"}
        mean = {a: mean[a] / actions.count(a) for a in "ABC"}
        gap = max(mean.values()) - min(mean.values())
        assert (gap > 0.03) == expect_gap, (kind, mean)


def test_trainer_config_follows_the_design():
    tok = grpo_config_kwargs(RunConfig(arm="token"), "o")
    think = grpo_config_kwargs(RunConfig(arm="think"), "o")
    assert tok["per_device_train_batch_size"] * tok["gradient_accumulation_steps"] == 32
    assert 32 % tok["num_generations"] == 0
    assert (tok["loss_type"], tok["scale_rewards"], tok["beta"]) == ("dr_grpo", False, 0.02)
    assert tok["num_iterations"] == 1 and tok["epsilon"] == 0.2
    assert tok["max_completion_length"] == 1 and think["max_completion_length"] == 128
    assert tok["max_prompt_length"] is None
    diff = {k for k in tok if tok[k] != think[k]}
    assert diff == {"max_completion_length"}
    assert grpo_config_kwargs(RunConfig(reward="shuffled"), "o") == tok
    assert "push_to_hub" not in tok
    assert tok["save_total_limit"] is None and tok["save_steps"] == 25  # all 8 kept


@dataclass
class F:
    type: object


def test_fit_to_trl_handles_old_and_new_versions():
    kw = {"loss_type": "dr_grpo", "scale_rewards": False, "beta": 0.02, "num_generations": 8}
    kw |= {"max_completion_length": 1, "made_up": 1}
    old = {k: F(bool) for k in kw if k != "made_up"}
    out, dropped = fit_to_trl(kw, old)
    assert out["scale_rewards"] is False and dropped == ["made_up"]
    new = dict(old, scale_rewards=F("str"))
    assert fit_to_trl(kw, new)[0]["scale_rewards"] == "none"
    with pytest.raises(RuntimeError):
        fit_to_trl(kw, {k: v for k, v in old.items() if k != "loss_type"})
    # a missing field asked to be None ("no limit") is not a silent change
    out, dropped = fit_to_trl(dict(kw, max_prompt_length=None), old)
    assert "max_prompt_length" not in out and dropped == ["made_up"]


def test_warmup_is_passed_as_steps():
    kw = grpo_config_kwargs(RunConfig(steps=200), "o")
    assert kw["warmup_steps"] == 10 and "warmup_ratio" not in kw


def test_lora_init_is_seeded_before_the_adapter_is_made():
    import inspect

    from trustrl.train import load_policy

    src = inspect.getsource(load_policy)
    assert src.index("torch.manual_seed(cfg.seed)") < src.index("get_peft_model(model")


def test_training_uses_gradient_checkpointing_on_the_t4():
    from trustrl.train import RunConfig, grpo_config_kwargs

    kw = grpo_config_kwargs(RunConfig(arm="think"), "out")
    assert kw["gradient_checkpointing"] is True
    assert kw["gradient_checkpointing_kwargs"] == {"use_reentrant": False}
    assert kw["per_device_train_batch_size"] * kw["gradient_accumulation_steps"] == 32


def test_think_log_counts_same_line_decisions(train_eps, tmp_path):
    rows = prompt_stream(train_eps, RunConfig(steps=2), SEED)[:4]
    outs = ["Check: ok\nDecision: A", "Check: ok; Decision: A", "Check: ok; Decision: B", "x"]
    log = tmp_path / "a.jsonl"
    call(TrustReward(RunConfig(arm="think"), log_path=log), rows, outs)
    line = json.loads(log.read_text().splitlines()[0])
    assert line["invalid"] == 0.75 and line["invalid_same_line"] == 0.5
    call(TrustReward(RunConfig(arm="token"), log_path=log), rows, ["A"] * 4)
    assert json.loads(log.read_text().splitlines()[1])["invalid_same_line"] is None
