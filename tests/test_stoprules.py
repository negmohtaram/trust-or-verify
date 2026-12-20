import json

from tests.test_baselines import built  # noqa: F401  (module fixture)
from trustrl.stoprules import (
    checkpoints,
    nearest,
    null_rule,
    seconds_per_step,
    smoke_advice,
    smoke_checks,
)


def _run(tmp_path, arm="think", invalid=0.05, zero_var=0.5, tokens=40.0, sps=30.0, **run):
    d = tmp_path / f"grpo-{arm}-correct-s17"
    d.mkdir()
    rec = {"config": {"arm": arm}, "fp16_logits_finite": True, "dropped_config_keys": []}
    rec.update(run)
    (d / "run.json").write_text(json.dumps(rec))
    acts = [
        {"step": s, "invalid": invalid, "zero_variance_groups": zero_var,
         "mean_completion_tokens": tokens if arm == "think" else None}
        for s in range(1, 21)
    ]  # fmt: skip
    (d / "actions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in acts))
    log = [{"step": s, "time": 1000 + s * sps + (60 if s <= 3 else 0)} for s in range(1, 21)]
    (d / "trainer_log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in log))
    return d


def test_speed_ignores_the_slow_first_steps():
    log = [{"step": 1, "time": 0}, {"step": 2, "time": 100}, {"step": 3, "time": 200}]
    log += [{"step": s, "time": 200 + (s - 3) * 10} for s in range(4, 12)]
    assert seconds_per_step(log) == 10


def test_healthy_think_smoke_passes(tmp_path):
    res = smoke_checks(_run(tmp_path))
    assert res["all_pass"]
    assert abs(res["seconds_per_step"] - 30) < 1e-9
    assert smoke_advice(res) == []


def test_each_rule_fires_on_its_own_number(tmp_path):
    res = smoke_checks(_run(tmp_path, invalid=0.3))
    assert not res["checks"]["format"]["pass"]
    assert any("Format rule" in x for x in smoke_advice(res))
    (tmp_path / "b").mkdir()
    res = smoke_checks(_run(tmp_path / "b", zero_var=0.95))
    assert not res["checks"]["signal"]["pass"]


def test_slow_think_arm_is_told_to_use_the_small_model(tmp_path):
    res = smoke_checks(_run(tmp_path, sps=60.0))  # 200 steps x 60 s = 3.33 h
    assert not res["checks"]["budget"]["pass"]
    assert any("0.5B" in x for x in smoke_advice(res))


def test_missing_lengths_and_fp16_overflow_are_caught(tmp_path):
    res = smoke_checks(_run(tmp_path, tokens=None, fp16_logits_finite=False))
    assert not res["checks"]["lengths"]["pass"]
    assert not res["checks"]["fp16"]["pass"]


def test_checkpoint_names_and_nearest_step():
    names = [
        "grpo-think-correct-s17-checkpoint-100",
        "grpo-think-correct-s17-checkpoint-150",
        "grpo-think-correct-s17",
        "prompt-token-strong",
    ]
    ck = checkpoints(names)
    assert ck == {("think", "correct"): {100: names[0], 150: names[1]}}
    assert nearest([100, 150]) == 100  # 120 is closer to 100
    assert nearest([125, 150]) == 125
    assert nearest([]) is None


def test_null_rule_fires_only_when_both_gaps_are_small(built):  # noqa: F811
    eps = built["val"]
    trust = {e.episode_id: "A" for e in eps}
    verify = {e.episode_id: "B" for e in eps}
    oracle_like = {e.episode_id: ("A" if e.candidate_correct else "C") for e in eps}
    rows = {
        "prompt-token-strong": verify,
        "grpo-token-correct-s17-checkpoint-125": verify,
        "grpo-token-shuffled-s17-checkpoint-125": trust,
    }
    res = {r["arm"]: r for r in null_rule(rows, eps, {"token": "prompt-token-strong"})}
    assert res["token"]["status"].startswith("NULL")  # equal to the prompt
    assert res["think"]["status"] == "not evaluable yet"
    rows["grpo-token-correct-s17-checkpoint-125"] = oracle_like
    res = {r["arm"]: r for r in null_rule(rows, eps, {"token": "prompt-token-strong"})}
    assert res["token"]["status"] == "go on" and res["token"]["step"] == 125
