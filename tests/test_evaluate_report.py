import json

import pytest

from tests.test_faults import SEED, synthetic_records
from trustrl.env import oracle_action
from trustrl.evaluate import (
    breakdown,
    cheap_actions,
    check_frozen,
    full_metrics,
    result_name,
    select_checkpoint,
    source_id,
    stratified_sample,
    sweep_contrasts,
    sweep_set,
)
from trustrl.faults import build_all
from trustrl.report import (
    blind_audit,
    bootstrap_mean,
    paired_bootstrap,
    risk_coverage_svg,
    table,
    think_sample,
    utilities,
)


@pytest.fixture(scope="module")
def built():
    recs = synthetic_records()
    keys = [r["unique_key"] for r in recs]
    splits = {"splits": {"train": keys[:240], "val": keys[240:320], "heldout_test": keys[320:]}}
    return build_all(recs, splits, SEED)


def test_full_metrics_adds_error_among_published(built):
    val = built["val"]
    m = full_metrics(["A"] * len(val), val)
    faulty = sum(not e.candidate_correct for e in val)
    assert m["error_among_published"] == round(faulty / len(val), 3)
    assert full_metrics(["C"] * len(val), val)["error_among_published"] is None


def test_breakdown_covers_every_episode(built):
    val = built["val"]
    b = breakdown([oracle_action(e) for e in val], val, lambda e: e.variant)
    assert sum(g["n"] for g in b.values()) == len(val)
    assert b["clean"]["A"] == 1.0  # the oracle trusts every clean episode


def test_cost_sweep_sets(built):
    val = built["val"]
    token = sweep_set(val, "token", SEED)
    assert len(token) == 4 * len(val)  # each source + 2 other c values + 1 other L value
    think = sweep_set(val, "think", SEED)
    assert len({source_id(e.episode_id) for e in think}) == min(200, len(val))
    assert sweep_set(val, "think", SEED) == think


def test_stratified_sample_keeps_the_mix(built):
    train = built["train"]
    s = stratified_sample(train, 200, SEED)
    assert len(s) <= 200 and len(s) >= 195
    share = sum(not e.candidate_correct for e in s) / len(s)
    base = sum(not e.candidate_correct for e in train) / len(train)
    assert abs(share - base) < 0.03


def test_sweep_contrasts_see_a_cost_aware_policy(built):
    eps = sweep_set(built["val"], "token", SEED)
    acts = ["B" if e.c < 0.5 else ("C" if e.L == 4 else "A") for e in eps]
    s = sweep_contrasts(acts, eps)
    assert s["verify_by_c"] == {"0.1": 1.0, "0.5": 0.0, "0.9": 0.0}
    assert s["trust_by_L"]["1"] > s["trust_by_L"]["4"]


def test_checkpoint_choice_prefers_the_earlier_step_on_ties():
    assert select_checkpoint({25: 0.61, 50: 0.64, 75: 0.64, 100: 0.6}) == 50


def test_test_split_needs_a_frozen_choice(tmp_path):
    frozen = tmp_path / "frozen.json"
    with pytest.raises(SystemExit):
        check_frozen("adapter", "iid_test", "runs/x/final", frozen)
    check_frozen("adapter", "val", "runs/x/final", frozen)  # validation is always allowed
    check_frozen("router", "iid_test", "router", frozen)  # no free choices left to tune
    frozen.write_text(json.dumps({"grpo-think-correct": "runs/x/final"}))
    check_frozen("adapter", "iid_test", "runs/x/final", frozen)


def test_cheap_methods_are_deterministic(built):
    val = built["val"]
    assert cheap_actions("router", val, built) == cheap_actions("router", val, built)


def rows_for(built, split):
    eps = built[split]
    return {
        "always_B": {e.episode_id: "B" for e in eps},
        "oracle": {e.episode_id: oracle_action(e) for e in eps},
        "grpo-token-correct": {
            e.episode_id: oracle_action(e) if i % 3 else "C" for i, e in enumerate(eps)
        },
    }


def test_utilities_refuse_missing_episodes(built):
    val = built["val"]
    with pytest.raises(ValueError):
        utilities({val[0].episode_id: "A"}, val)


def test_bootstrap_interval_contains_the_mean(built):
    val = built["val"]
    util = utilities(rows_for(built, "val")["always_B"], val)
    mean, lo, hi = bootstrap_mean(util, val, draws=500)
    assert lo <= mean <= hi and hi - lo > 0
    c = utilities({e.episode_id: "C" for e in val}, val)
    assert bootstrap_mean(c, val, draws=200)[1:] == pytest.approx((-0.15, -0.15))


def test_bootstrap_moves_both_episodes_of_a_ticket_together(built):
    # Give the two episodes of each ticket +1 and -1. Every ticket then averages 0, so a
    # ticket-level resample has no spread at all; an episode-level resample would.
    val = built["val"]
    seen, util = set(), {}
    for e in val:
        util[e.episode_id] = -1.0 if e.ticket in seen else 1.0
        seen.add(e.ticket)
    mean, lo, hi = bootstrap_mean(util, val, draws=300)
    assert (mean, lo, hi) == pytest.approx((0.0, 0.0, 0.0))


def test_paired_bootstrap(built):
    val, rows = built["val"], rows_for(built, "val")
    u = utilities(rows["oracle"], val)
    same = paired_bootstrap(u, u, val, draws=200)
    assert same["diff"] == 0 and same["ci"] == [0, 0] and not same["excludes_0"]
    better = paired_bootstrap(u, utilities(rows["always_B"], val), val, draws=500)
    assert better["diff"] > 0 and better["excludes_0"]


def test_table_and_plot(built):
    split_rows = {"val": rows_for(built, "val")}
    md, stats = table(split_rows, {"val": built["val"]}, draws=200)
    assert md.splitlines()[2].startswith("| Always verify")
    assert md.splitlines()[-1].startswith("| Oracle")
    assert "GRPO correct, token" in md
    svg = risk_coverage_svg(stats, ["val"])
    assert svg.count("<circle") == 3


def test_think_sample_hides_the_truth_until_after_the_output(built):
    val = built["val"]
    rows = [
        {"episode_id": e.episode_id, "action": a, "output": "Fields agree.\nDecision: " + a}
        for e, a in zip(val, ["A", "B", "A", "C"] * len(val), strict=False)
    ]
    md = think_sample(rows, val, n=12)
    assert md.count("## ") == 12
    first = md.split("## ")[1]
    assert first.index("Model output") < first.index("Hidden:")


def test_blind_audit_hides_method_names(built):
    held = built["heldout_test"]
    rows = rows_for(built, "heldout_test")
    md, key = blind_audit(rows, held, n=20)
    assert sorted(key.values()) == sorted(rows)
    for name in rows:
        assert name not in md
    assert md.count("## ") <= 20


def test_result_names_match_the_report_labels():
    assert result_name("prompt", "think", "strong", 4, None, False) == "prompt-think-strong-4shot"
    run = "outputs/runs/grpo-think-correct-s17"
    assert result_name("adapter", "think", "strong", 0, run + "/final", False) == (
        "grpo-think-correct-s17"
    )
    assert result_name("adapter", "think", "strong", 0, run + "/checkpoint-50", True) == (
        "grpo-think-correct-s17-checkpoint-50-sweep"
    )
    assert result_name("router", "token", "strong", 0, None, False) == "router"


def test_sampling_is_seeded_per_episode_and_matches_training():
    from trustrl.prompt_eval import sample_seed, sampling_kwargs

    assert sampling_kwargs(None) == {"do_sample": False}
    kw = sampling_kwargs(7)
    assert kw["do_sample"] and kw["temperature"] == 1.0 and kw["top_p"] == 1.0
    assert kw["top_k"] == 0
    assert sample_seed("val-Q1-1", 0) == sample_seed("val-Q1-1", 0)
    assert len({sample_seed("val-Q1-1", k) for k in range(4)}) == 4


def test_sampled_rows_summary_and_report_column(built, tmp_path):  # noqa: F811
    import json as _json

    from trustrl.evaluate import sampled_summary, write
    from trustrl.prompt_eval import run
    from trustrl.report import load_rows, sampled_table

    val = built["val"][:40]

    def fake(messages, arm, seed=None):  # token arm, A/B/C ids picked by the seed
        return [32, 33, 34][(seed or 0) % 3], False

    per = [[r["action"] for r in run(fake, val, "token", True, sample=k)[0]] for k in range(4)]
    rows = [
        {"episode_id": e.episode_id, "ticket": e.ticket, "actions": [p[i] for p in per]}
        for i, e in enumerate(val)
    ]
    assert all(len(r["actions"]) == 4 for r in rows)
    summ = sampled_summary(rows, val)
    assert summ["samples"] == 4 and summ["metrics"]["n"] == 160
    out = tmp_path / "eval"
    write(out / "val", "prompt-token-strong-sampled4", rows, summ)
    write(out / "val", "always_B", [{"episode_id": e.episode_id, "action": "B"} for e in val], {})
    assert set(load_rows("val", out)) == {"always_B"}  # sampled files stay out of the table
    md = sampled_table("val", val, draws=100, root=out)
    assert "Strong prompt, token" in md and "| 4 |" in md
    assert _json.loads((out / "val" / "prompt-token-strong-sampled4.summary.json").read_text())


def test_failure_examples_pick_one_per_fault_and_a_costly_caution(built):  # noqa: F811
    from trustrl.report import failure_examples

    val = built["val"]
    trust = [{"episode_id": e.episode_id, "action": "A", "output": "A"} for e in val]
    md = failure_examples(trust, val)
    for v in {e.variant for e in val} - {"clean", "near_miss"}:
        assert f"Wrong assertion · {v}" in md
    assert "Costly caution" not in md  # trusting everything never over-checks
    verify = [{"episode_id": e.episode_id, "action": "B", "output": "B"} for e in val]
    md = failure_examples(verify, val)
    assert "Wrong assertion" not in md and md.count("Costly caution") == 1
    assert failure_examples(verify, val) == md  # seeded, not cherry-picked


def test_format_cost_counts_invalid_outputs_as_abstain(built):
    from trustrl.report import format_cost, format_cost_md

    val = built["val"]
    clean = {e.episode_id: "C" for e in val}
    broken = dict(clean)
    first = val[0].episode_id
    broken[first] = None
    items = format_cost({"always_C": clean, "prompt-think-strong": broken}, val, draws=50)
    assert [d["name"] for d in items] == ["prompt-think-strong"]  # no invalid -> no row
    d = items[0]
    assert d["invalid"] == round(1 / len(val), 3)
    assert d["invalid_as_abstain"] == round(-0.15, 4)
    # one invalid output costs (-L - 0.25) - (-0.15) = L + 0.10 on that episode
    assert abs(d["format_cost"] - (val[0].L + 0.10) / len(val)) < 1e-3
    assert "Format cost on val" in format_cost_md(items, "val")
    assert format_cost_md([], "val") == ""
