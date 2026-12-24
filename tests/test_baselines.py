from collections import Counter

import pytest

from tests.test_faults import SEED, synthetic_records
from trustrl.baselines import (
    FEATURE_NAMES,
    V2_DROPPED,
    RiskRouter,
    costs_only_actions,
    costs_only_table,
    evaluate,
    fit_logistic,
    pair_counts_from,
    parse_response,
    router_features,
)
from trustrl.env import action_rewards, cost_sweep, oracle_action
from trustrl.faults import build_all, render_tool_response, visible_view
from trustrl.prompts import build_messages, cost_line, user_message


@pytest.fixture(scope="module")
def built():
    recs = synthetic_records()
    keys = [r["unique_key"] for r in recs]
    splits = {"splits": {"train": keys[:240], "val": keys[240:320], "heldout_test": keys[320:]}}
    return build_all(recs, splits, SEED)


def test_parser_reads_both_templates_the_same(built):
    for e in built["heldout_test"][:40]:
        nested = visible_view(e)
        kv = {**nested, "template": "kv"}
        a = parse_response(render_tool_response(nested))
        b = parse_response(render_tool_response(kv))
        a.pop("intake"), b.pop("intake")
        assert a == b


def test_router_features_equal_across_templates(built):
    """DESIGN must-pass: features on a held-out episode equal its features when the same
    episode is rendered in the training template."""
    pairs = pair_counts_from(built["train"])
    for e in built["heldout_test"]:
        nested = visible_view(e)
        kv = {**nested, "template": "kv"}
        assert router_features(nested, pairs) == router_features(kv, pairs)


def test_feature_vector_shape(built):
    x = router_features(visible_view(built["train"][0]), Counter())
    assert len(x) == len(FEATURE_NAMES) and x[0] == 1.0


def test_logistic_regression_learns_a_separable_rule():
    X = [[1.0, float(i % 2)] for i in range(40)]
    y = [i % 2 for i in range(40)]
    w = fit_logistic(X, y, steps=500)
    assert w[1] > 2 and w[0] < 0


def test_router_beats_every_constant_policy_and_stays_below_the_oracle(built):
    train, val = built["train"], built["val"]
    router = RiskRouter(train)
    router.calibrate(val)
    assert all(0.0 <= router.p(e) <= 1.0 for e in val)
    r = evaluate([router.act(e) for e in val], val)["utility"]
    best_constant = max(evaluate([a] * len(val), val)["utility"] for a in "ABC")
    oracle = evaluate([oracle_action(e) for e in val], val)["utility"]
    assert best_constant < r <= oracle + 1e-9


def test_evaluate_metrics_on_known_cases(built):
    val = built["val"]
    always_c = evaluate(["C"] * len(val), val)
    assert always_c["utility"] == pytest.approx(-0.15) and always_c["coverage"] == 0
    assert always_c["wrong_assertion_rate"] == 0  # zero errors, still useless (P1)
    invalid = evaluate([None] * len(val), val)
    assert invalid["invalid_rate"] == 1.0
    oracle = evaluate([oracle_action(e) for e in val], val)["utility"]
    best = sum(max(action_rewards(e).values()) for e in val) / len(val)
    assert oracle == pytest.approx(best, abs=1e-4)


def test_prompts_contain_no_hidden_state(built):
    systems = set()
    for e in built["train"][:60] + built["heldout_test"][:20]:
        for arm in ("token", "think"):
            msgs = build_messages(visible_view(e), arm, strong=True)
            systems.add((arm, msgs[0]["content"]))
            text = msgs[-1]["content"]  # the episode part
            assert e.ticket not in text
            for word in ("gold", "variant", "near_miss", "wrong_entity", "stale", "drift"):
                assert word not in text.lower()
    assert len(systems) == 2  # the instruction never depends on the episode


def test_cost_sweep_prompts_differ_only_in_the_cost_line(built):
    e = built["train"][1]
    base = user_message(visible_view(e)).splitlines()
    for v in cost_sweep(e):
        other = user_message(visible_view(v)).splitlines()
        diff = [i for i, (a, b) in enumerate(zip(base, other, strict=True)) if a != b]
        assert diff == [len(base) - 1]
        assert other[-1] == cost_line(v.c, v.q, v.L)


def test_arm_instructions_and_shots(built):
    view = visible_view(built["train"][0])
    token = build_messages(view, "token")
    think = build_messages(view, "think", strong=True)
    assert token[0]["content"].endswith("Answer with exactly one letter: A, B or C.")
    assert "Decision: A, Decision: B or Decision: C" in think[0]["content"]
    assert "1.15·(check probability)" in think[0]["content"]
    shot = (visible_view(built["train"][2]), "Decision: B")
    msgs = build_messages(view, "think", strong=True, shots=[shot])
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]


def test_costs_only_reads_nothing_but_the_costs_and_beats_constants(built):
    train, val = built["train"], built["val"]
    table = costs_only_table(train)
    assert len(table) == len({(e.c, e.L, e.q) for e in train})
    acts = costs_only_actions(train, val)
    for e, a in zip(val, acts, strict=True):
        assert a == table[(e.c, e.L, e.q)]
    u = evaluate(acts, val)["utility"]
    assert u > max(evaluate([a] * len(val), val)["utility"] for a in "ABC")


def test_router_v2_sees_the_same_features_on_training_episodes(built):
    pairs = pair_counts_from(built["train"])
    for e in built["train"]:
        v1 = router_features(visible_view(e), pairs)
        v2 = router_features(visible_view(e), pairs, candidate_text=True)
        assert v1 == v2  # the candidate is read from the shown field in every training episode


def test_router_v2_drops_the_feature_that_always_fires_with_the_mismatch(built):
    pairs = pair_counts_from(built["train"])
    i = FEATURE_NAMES.index("candidate_not_in_field")
    for e in built["train"]:
        x = router_features(visible_view(e), pairs)
        assert x[V2_DROPPED] == x[i]
    r2 = RiskRouter(built["train"], version=2)
    assert len(r2.w) == len(FEATURE_NAMES) - 1
