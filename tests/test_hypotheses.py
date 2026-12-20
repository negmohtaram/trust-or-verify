import json

from tests.test_baselines import built  # noqa: F401  (module fixture)
from trustrl.env import cost_sweep, oracle_action
from trustrl.hypotheses import (
    breakdowns_md,
    grpo_results,
    h1_verdict,
    hypothesis_contrasts,
    parse_name,
    positive_verdict,
    sweep_effects,
)
from trustrl.train import MODEL, RunConfig, model_tag, root_model


def test_run_names_parse_with_and_without_model_tag():
    assert parse_name("grpo-think-correct-s17") == {
        "arm": "think", "reward": "correct", "tag": "", "seed": 17, "step": None,
    }  # fmt: skip
    p = parse_name("grpo-token-shuffled-qwen2.5-0.5b-instruct-s17-checkpoint-125")
    assert (p["tag"], p["step"], p["reward"]) == ("qwen2.5-0.5b-instruct", 125, "shuffled")
    assert parse_name("prompt-token-strong") is None
    assert parse_name("warmstart") is None


def test_small_model_runs_get_their_own_names(tmp_path):
    assert model_tag(MODEL) == ""
    assert RunConfig(arm="token").name == "grpo-token-correct-s17"
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "warmstart.json").write_text(json.dumps({"base_model": MODEL}))
    assert root_model(str(ws)) == MODEL
    assert RunConfig(arm="think", model=str(ws)).name == "grpo-think-correct-s17"
    small = "Qwen/Qwen2.5-0.5B-Instruct"
    (ws / "warmstart.json").write_text(json.dumps({"base_model": small}))
    assert (
        RunConfig(arm="think", model=str(ws)).name == "grpo-think-correct-qwen2.5-0.5b-instruct-s17"
    )
    assert (
        RunConfig(arm="token", model=small).name == "grpo-token-correct-qwen2.5-0.5b-instruct-s17"
    )


def test_one_result_per_run_frozen_choice_first():
    names = ["grpo-think-correct-s17", "grpo-think-correct-s17-checkpoint-100", "router"]
    assert grpo_results(names) == {("think", "correct", ""): "grpo-think-correct-s17"}
    chosen = {"grpo-think-correct-s17-checkpoint-100"}
    assert grpo_results(names, chosen)[("think", "correct", "")] == names[1]


def test_verdicts_follow_the_design_wording():
    assert h1_verdict(0.05, 0.20) == "supported"
    assert h1_verdict(0.01, 0.08).startswith("falsified")  # positive but below target
    assert h1_verdict(-0.05, 0.20).startswith("inconclusive")  # wide
    assert h1_verdict(-0.10, 0.05).startswith("falsified")
    assert positive_verdict(0.01, 0.1) == "supported"
    assert positive_verdict(-0.2, -0.01) == "reversed"
    assert positive_verdict(-0.1, 0.1).startswith("not supported")


def _rows(built):  # noqa: F811
    val = built["val"]
    good = {e.episode_id: oracle_action(e) for e in val}
    verify = {e.episode_id: "B" for e in val}
    return val, good, verify


def test_contrasts_name_each_hypothesis(built):  # noqa: F811
    val, good, verify = _rows(built)
    rows = {
        "prompt-token-strong": verify,
        "prompt-think-strong": verify,
        "warmstart": verify,
        "router": verify,
        "grpo-token-correct-s17": verify,
        "grpo-think-correct-s17": good,
        "grpo-think-shuffled-s17": verify,
    }
    same = {n: {"backbone_root": MODEL} for n in rows}
    cs = hypothesis_contrasts("val", rows, val, same, draws=300)
    got = {(c["hypothesis"], c["method"], c["minus"]): c["verdict"] for c in cs}
    assert got[("H1", "grpo-think-correct-s17", "warmstart")] == "supported"
    assert got[("H1", "grpo-think-correct-s17", "grpo-think-shuffled-s17")] == "supported"
    assert got[("H2", "grpo-think-correct-s17", "grpo-token-correct-s17")] == "supported"
    assert got[("H3", "grpo-think-correct-s17", "router")] == "supported"
    assert got[("H1", "grpo-token-correct-s17", "prompt-token-strong")].startswith("falsified")
    # no contrast against the constants or the oracle
    assert not any(c["minus"].startswith(("always_", "oracle")) for c in cs)


def test_h2_is_invalid_across_model_sizes(built):  # noqa: F811
    val, good, verify = _rows(built)
    rows = {"grpo-token-correct-s17": verify, "grpo-think-correct-s17": good}
    roots = {
        "grpo-token-correct-s17": {"backbone_root": MODEL},
        "grpo-think-correct-s17": {"backbone_root": "Qwen/Qwen2.5-0.5B-Instruct"},
    }
    (h2,) = [c for c in hypothesis_contrasts("val", rows, val, roots, draws=100)]
    assert h2["verdict"].startswith("invalid")


def test_heldout_split_gives_h4_only(built):  # noqa: F811
    eps = built["heldout_test"]
    rows = {
        "grpo-token-correct-s17": {e.episode_id: oracle_action(e) for e in eps},
        "prompt-token-strong": {e.episode_id: "B" for e in eps},
        "router": {e.episode_id: "B" for e in eps},
    }
    cs = hypothesis_contrasts("heldout_test", rows, eps, draws=100)
    assert {c["hypothesis"] for c in cs} == {"H4"} and len(cs) == 2


def test_sweep_sees_a_cost_aware_policy_and_a_blind_one(built):  # noqa: F811
    eps = []
    for e in built["val"][:120]:
        eps += [e, *cost_sweep(e)]
    aware = {e.episode_id: ("B" if e.c < 0.5 else "A" if e.L < 2 else "C") for e in eps}
    res = sweep_effects(aware, eps, draws=300)
    assert res["verify_c0.1_minus_c0.9"]["diff"] > 0.5
    assert res["verdict"] in ("supported", "not supported")
    blind = {e.episode_id: "B" for e in eps}
    res = sweep_effects(blind, eps, draws=300)
    assert res["verify_c0.1_minus_c0.9"]["diff"] == 0
    assert res["verdict"] == "not supported"


def test_breakdowns_list_every_variant(built):  # noqa: F811
    val, good, verify = _rows(built)
    md = breakdowns_md({"oracle": good, "always_B": verify}, val, "val")
    for v in {e.variant for e in val}:
        assert v in md
    assert "Always verify" in md and "c = 0.5" in md
