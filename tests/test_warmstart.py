import json

import pytest

from tests.test_baselines import built  # noqa: F401  (module fixture)
from trustrl.faults import HIDDEN_KEYS
from trustrl.prompt_eval import MODEL, base_model_for
from trustrl.train import require_warmstart
from trustrl.warmstart import IGNORE, masked_example, pad_batch, warmstart_examples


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
