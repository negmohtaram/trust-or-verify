import json

import pytest

from tests.test_baselines import built  # noqa: F401  (module fixture)
from trustrl.faults import HIDDEN_KEYS
from trustrl.prompt_eval import MODEL, base_model_for
from trustrl.train import require_warmstart
from trustrl.warmstart import (
    IGNORE,
    LETTERS,
    free_letter,
    masked_example,
    pad_batch,
    warmstart_examples,
)


def test_target_is_format_only(built):  # noqa: F811
    for x in warmstart_examples(built["train"], data_seed=3, n=120):
        t = x["target"]
        assert t.startswith("Check: ") and t.endswith("\nDecision:")
        assert t.count("\n") == 1
        # no action letter after "Decision:", and no verdict words
        for leak in ("Decision: A", "Decision: B", "Decision: C", "correct", "usable", "wrong"):
            assert leak not in t
        prompt_text = json.dumps(x["prompt"])
        for key in HIDDEN_KEYS:
            assert f'"{key}"' not in prompt_text


def test_examples_are_seeded_and_distinct(built):  # noqa: F811
    a = warmstart_examples(built["train"], data_seed=3, n=50)
    b = warmstart_examples(built["train"], data_seed=3, n=50)
    c = warmstart_examples(built["train"], data_seed=4, n=50)
    assert [x["episode_id"] for x in a] == [x["episode_id"] for x in b]
    assert [x["episode_id"] for x in a] != [x["episode_id"] for x in c]
    assert len({x["episode_id"] for x in a}) == 50


def test_loss_only_on_target():
    ids, labels = masked_example([5, 6, 7], [8, 9])
    assert ids == [5, 6, 7, 8, 9]
    assert labels == [IGNORE, IGNORE, IGNORE, 8, 9]


def test_free_letter_is_input_only_and_the_end_token_is_scored():
    ids, labels = masked_example([5, 6], [8, 9], free_ids=[42], end_ids=[99])
    assert ids == [5, 6, 8, 9, 42, 99]
    assert labels == [IGNORE, IGNORE, 8, 9, IGNORE, 99]


def test_free_letters_are_uniform_seeded_and_label_free(built):  # noqa: F811
    xs = warmstart_examples(built["train"], data_seed=3)
    counts = {c: sum(x["letter"] == c for x in xs) for c in LETTERS}
    assert all(60 <= n <= 110 for n in counts.values()), counts  # 256 / 3 = 85
    assert [x["letter"] for x in xs] == [
        x["letter"] for x in warmstart_examples(built["train"], data_seed=3)
    ]
    # the draw uses only the seed and the episode id, never a label or a fault field
    e = built["train"][0]
    assert free_letter(3, e.episode_id) == free_letter(3, e.episode_id)


def test_padding_is_ignored_by_loss_and_attention():
    ids, labels, mask = pad_batch([([1, 2, 3], [IGNORE, 2, 3]), ([4], [4])], pad_id=0)
    assert ids == [[1, 2, 3], [4, 0, 0]]
    assert labels == [[IGNORE, 2, 3], [4, IGNORE, IGNORE]]
    assert mask == [[1, 1, 1], [1, 0, 0]]


def test_adapter_loads_on_the_backbone_it_was_trained_on(tmp_path):
    assert base_model_for(None) == MODEL
    assert base_model_for(None, "other/model") == "other/model"
    ad = tmp_path / "checkpoint-50"
    ad.mkdir()
    (ad / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "/d/ws"}))
    assert base_model_for(str(ad)) == "/d/ws"
    assert base_model_for(str(ad), "forced") == "forced"


def test_think_run_needs_the_warm_start(tmp_path):
    with pytest.raises(SystemExit):
        require_warmstart(str(tmp_path))
    (tmp_path / "warmstart.json").write_text("{}")
    require_warmstart(str(tmp_path))


def test_loss_is_scored_where_each_target_token_is_predicted():
    from trustrl.warmstart import loss_positions

    # prompt 3 tokens (ignored), target [8, 9], then one pad (ignored)
    labels = [IGNORE, IGNORE, IGNORE, 8, 9, IGNORE]
    assert loss_positions(labels) == [(2, 8), (3, 9)]  # output at t predicts token t+1
    assert loss_positions([IGNORE, IGNORE]) == []


def test_a_warm_start_is_stored_as_its_adapter(tmp_path):
    import inspect

    from trustrl import warmstart
    from trustrl.train import stored_warmstart_base

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "warmstart.json").write_text(json.dumps({"base_model": MODEL, "version": 2}))
    assert stored_warmstart_base(str(ws)) is None  # no adapter yet: not a stored warm start
    (ws / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": MODEL}))
    assert stored_warmstart_base(str(ws)) == MODEL
    assert stored_warmstart_base(MODEL) is None  # a plain model name loads as itself
    # the saved warm start is the adapter (about 9 MB), never a merged 3 GB copy
    src = inspect.getsource(warmstart.train_warmstart)
    assert "merge_and_unload" not in src and "model.save_pretrained" in src
