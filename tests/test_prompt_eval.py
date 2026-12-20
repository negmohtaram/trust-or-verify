import pytest

from tests.test_baselines import built  # noqa: F401  (module fixture)
from trustrl.env import oracle_action
from trustrl.faults import visible_view
from trustrl.parse import parse_think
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


class FakeV5Tokenizer:
    """Mimics transformers v5: apply_chat_template returns a dict unless tokenize=False."""

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=True, **kw):
        text = "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<assistant>"
        if tokenize:
            return {"input_ids": [[1, 2, 3]], "attention_mask": [[1, 1, 1]]}
        return text

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [ord(ch) for ch in text]}


def test_chat_input_ids_is_a_flat_list_under_transformers_v5():
    from trustrl.prompts import chat_input_ids

    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
    ids = chat_input_ids(FakeV5Tokenizer(), msgs)
    assert ids == [ord(ch) for ch in "<system>sys<user>hi<assistant>"]


def test_input_lengths_counts_tokens_not_dict_keys(built):  # noqa: F811
    from trustrl.prompt_eval import input_lengths

    val = built["val"][:10]
    lengths = input_lengths(FakeV5Tokenizer(), val, "token", strong=True)
    assert lengths["p50"] > 100  # a real prompt length, not len(dict) == 2


def test_think_shots_show_a_visible_check_and_never_the_answer(built):  # noqa: F811
    from trustrl.prompts import system_message, visible_check

    assert "Check:" in system_message("think", strong=True)
    for e in built["train"][:80]:
        line = visible_check(visible_view(e))
        assert line.startswith("Check: ") and "\n" not in line
        assert "correct" not in line.lower() and "usable" not in line.lower()
        ans = shot_answer(e, "think")
        assert parse_think(ans, truncated=False) == oracle_action(e)
