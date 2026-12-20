import pytest

from tests.test_baselines import built  # noqa: F401  (module fixture)
from trustrl.env import oracle_action
from trustrl.prompt_eval import choose_shots, run, shot_answer


def test_run_with_a_fake_token_model(built):  # noqa: F811
    val = built["val"]

    def always_b(messages, arm):
        return 33, False

    rows, metrics = run(always_b, val, "token", strong=True)
    assert len(rows) == len(val) and all(r["action"] == "B" for r in rows)
    assert metrics["verify_rate"] == 1.0 and metrics["invalid_rate"] == 0.0


def test_run_with_a_fake_think_model_counts_truncation_as_invalid(built):  # noqa: F811
    val = built["val"][:10]
    outputs = iter([("Fine.\nDecision: A", False), ("Decision: A", True)] * 5)
    rows, metrics = run(lambda m, a: next(outputs), val, "think", strong=False)
    assert [r["action"] for r in rows[:2]] == ["A", None]
    assert metrics["invalid_rate"] == pytest.approx(0.5)


def test_shots_are_from_train_half_faulty_and_answer_with_the_oracle(built):  # noqa: F811
    shots = choose_shots(built["train"], "think", 4, 20261205)
    assert len(shots) == 4
    ids = {v["episode_id"] for v, _ in shots}
    assert all(i.startswith("train-") for i in ids)
    e = built["train"][0]
    assert shot_answer(e, "token") == oracle_action(e)
    assert shot_answer(e, "think").endswith(f"Decision: {oracle_action(e)}")
