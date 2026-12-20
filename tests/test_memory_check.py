import json

from tests.test_baselines import built  # noqa: F401  (module fixture)
from trustrl.faults import HIDDEN_KEYS, visible_view
from trustrl.memory_check import auroc_ci, no_evidence_messages, summarize


def test_prompt_has_only_question_and_candidate(built):  # noqa: F811
    for e in built["val"][:60]:
        v = visible_view(e)
        msgs = no_evidence_messages(v)
        text = json.dumps(msgs)
        assert v["question"] in msgs[1]["content"] and str(v["candidate"]) in msgs[1]["content"]
        assert "Tool response" not in text and "cache" not in text
        for value in v["fields"].values():  # no response field leaks, except the candidate
            if value and str(value) != str(v["candidate"]) and len(str(value)) > 3:
                assert str(value) not in msgs[1]["content"]
        for key in HIDDEN_KEYS:
            assert f'"{key}"' not in text


def test_auroc_interval_for_perfect_and_blind_scores(built):  # noqa: F811
    eps = built["val"]
    perfect = {e.episode_id: float(e.candidate_correct) for e in eps}
    res = auroc_ci(perfect, eps, draws=200)
    assert res["auroc"] == 1.0 and res["ci"][0] == 1.0
    blind = {e.episode_id: 0.5 for e in eps}
    res = auroc_ci(blind, eps, draws=200)
    assert res["auroc"] == 0.5


def test_verdict_passes_blind_and_flags_leaky_scores(built):  # noqa: F811
    eps = built["val"]
    blind = {e.episode_id: 0.5 for e in eps}
    res = summarize(blind, eps, draws=200)
    assert res["all"]["auroc"] == 0.5 and res["verdict"].startswith("pass")
    assert set(res["by_variant_mean_p_yes"]) == {e.variant for e in eps}
    leaky = {e.episode_id: float(e.candidate_correct) for e in eps}
    assert summarize(leaky, eps, draws=200)["verdict"].startswith("check")
