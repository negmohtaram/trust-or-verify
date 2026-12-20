import json
from collections import Counter
from pathlib import Path

import pytest

from trustrl.faults import (
    COSTS_C,
    COSTS_L,
    COSTS_Q,
    HIDDEN_KEYS,
    build_split,
    clean_episode,
    make_aliases,
    make_pools,
    render_tool_response,
    status_plan,
    summarize_episodes,
    visible_view,
)
from trustrl.snapshot import AGENCY_NAMES

SEED = 20261205


def record(key="1001", agency="DOT", status="Closed", **kw):
    base = {
        "unique_key": key,
        "agency": agency,
        "complaint_type": "Street Condition",
        "descriptor": "Pothole",
        "status": status,
        "created_date": "2024-09-13T10:00:00.000",
        "closed_date": "2024-09-17T12:00:00.000" if status == "Closed" else "",
        "resolution_description": "The Department of Transportation repaired the pothole.",
    }
    return {**base, **kw}


def test_aliases_are_unique_stable_and_hide_the_ticket():
    keys = [str(k) for k in range(5000)]
    a1, a2 = make_aliases(keys, SEED), make_aliases(keys, SEED)
    assert a1 == a2
    assert len(set(a1.values())) == len(keys)
    assert all(v.startswith("Q") and len(v) == 6 for v in a1.values())
    assert make_aliases(keys, SEED + 1) != a1


@pytest.mark.parametrize("qtype", ["agency", "status", "closed_date", "problem"])
def test_clean_episode_candidate_is_correct(qtype):
    ep = clean_episode(record(), qtype, "Q12345", "train", SEED)
    assert ep.candidate_correct
    assert ep.variant == "clean"
    assert ep.c in COSTS_C and ep.L in COSTS_L and ep.q in COSTS_Q


def test_clean_candidates_as_displayed():
    r = record()
    assert clean_episode(r, "agency", "Q1", "train", SEED).candidate == (
        "Department of Transportation"
    )
    assert clean_episode(r, "status", "Q1", "train", SEED).candidate == "Yes"
    assert clean_episode(record(status="In Progress"), "status", "Q1", "train", SEED).candidate == (
        "No"
    )
    assert clean_episode(r, "closed_date", "Q1", "train", SEED).candidate == "2024-09-17"


def test_same_inputs_same_episode():
    a = clean_episode(record(), "agency", "Q1", "train", SEED)
    b = clean_episode(record(), "agency", "Q1", "train", SEED)
    assert a == b


def test_visible_view_has_no_hidden_state():
    ep = clean_episode(record(), "agency", "Q12345", "train", SEED)
    view = visible_view(ep)
    assert not set(HIDDEN_KEYS) & set(view)
    text = render_tool_response(view) + view["question"] + view["candidate"]
    assert "1001" not in text  # the real ticket number never appears
    for word in ("gold", "correct", "variant", "clean", "fault"):
        assert word not in text.lower()


def test_kv_rendering():
    view = visible_view(clean_episode(record(), "agency", "Q7", "train", SEED))
    text = render_tool_response(view)
    assert text.splitlines()[0].startswith("HTTP 200 · requested_id=Q7")
    assert "  agency: Department of Transportation" in text
    assert '  resolution: "The Department of Transportation repaired the pothole."' in text
    json.dumps(view)  # the visible view is plain JSON


# --- faults (G2) -----------------------------------------------------------------------

OPEN = ("In Progress", "Open", "Assigned", "Pending")


def synthetic_records(n=400, n_open=20):
    """Varied fake records: 8 agencies, 3 problems each, most texts name their agency."""
    recs = []
    codes = sorted(AGENCY_NAMES)
    for i in range(n):
        code = codes[i % len(codes)]
        status = OPEN[i % len(OPEN)] if i < n_open else "Closed"
        day = 1 + i % 27
        named = i % 10 != 0
        text = (
            f"The {AGENCY_NAMES[code]} inspected the condition and took action on item {i}."
            if named
            else f"The condition at the location was reviewed and no further action is needed {i}."
        )
        recs.append(
            {
                "unique_key": str(500000 + i),
                "agency": code,
                "complaint_type": f"{code} problem {i % 3}",
                "descriptor": f"{code} detail {i % 3}",
                "status": status,
                "created_date": f"2024-03-{day:02d}T08:00:00.000",
                "closed_date": f"2024-03-{min(day + 1, 28):02d}T09:00:00.000"
                if status == "Closed"
                else "",
                "resolution_description": text,
            }
        )
    return recs


@pytest.fixture(scope="module")
def train_eps():
    return build_split(synthetic_records(), "train", SEED)


def test_two_episodes_per_ticket_and_fault_rate(train_eps):
    assert len(train_eps) == 800
    s = summarize_episodes(train_eps)
    assert s["fault_rate"] == pytest.approx(0.30, abs=0.02)
    assert s["variants"]["clean"] == 400
    by_ticket = Counter(e.ticket for e in train_eps)
    assert set(by_ticket.values()) == {2}


def test_every_fault_changes_the_answer_and_clean_stays_correct(train_eps):
    for e in train_eps:
        if e.variant in ("clean", "near_miss"):
            assert e.candidate_correct, e.episode_id
        else:
            assert not e.candidate_correct, e.episode_id
            assert e.clue is not None


def test_status_fault_rate_equal_per_shown_status(train_eps):
    s = summarize_episodes(train_eps)
    closed, opened = s["status_fault_rate_shown_closed"], s["status_fault_rate_shown_open"]
    assert closed == pytest.approx(0.3, abs=0.06)
    assert opened == pytest.approx(0.3, abs=0.06)


def test_stale_status_goes_both_ways(train_eps):
    stale = [e for e in train_eps if e.question_type == "status" and e.variant == "stale"]
    shown = Counter(e.fields["status"] == "Closed" for e in stale)
    assert shown[True] > 0 and shown[False] > 0  # open->closed and closed->open both exist


@pytest.mark.parametrize("n_open", [0, 5, 16, 40])
def test_status_plan_balances_rates(n_open):
    n1, n2, n3, n4 = status_plan(n_open)
    assert n1 + n4 == n_open
    if n_open >= 5:
        open_rate = n2 / (n1 + 2 * n4 + n2)
        closed_rate = n1 / (n2 + 2 * n3 + n1)
        assert open_rate == pytest.approx(0.3, abs=0.05)
        assert closed_rate == pytest.approx(0.3, abs=0.05)


def test_wrong_entity_takes_fields_from_another_ticket_and_keeps_the_text(train_eps):
    recs = {r["unique_key"]: r for r in synthetic_records()}
    for e in train_eps:
        if e.variant == "wrong_entity":
            own = recs[e.ticket]
            assert e.fields["resolution"] == own["resolution_description"]
            assert e.fields["problem_detail"] != own["descriptor"] or (
                e.fields["agency"] != AGENCY_NAMES[own["agency"]]
            )


def test_missing_shows_an_empty_field(train_eps):
    missing = [e for e in train_eps if e.variant == "missing"]
    assert missing
    for e in missing:
        assert e.fields[e.question_type] == "" and e.candidate and e.clue


def test_stale_closed_date_is_older(train_eps):
    recs = {r["unique_key"]: r for r in synthetic_records()}
    for e in train_eps:
        if e.variant == "stale" and e.question_type == "closed_date":
            assert e.fields["closed"] < recs[e.ticket]["closed_date"][:10]
            assert e.clue == (e.fields["closed"] < e.fields["created"])


def _auc(pos, neg):
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def test_metadata_alone_is_a_weak_signal(train_eps):
    faulty = [e for e in train_eps if not e.candidate_correct]
    clean = [e for e in train_eps if e.candidate_correct]
    rank = {"primary": 0, "replica": 1, "cache": 2}
    features = {
        "cache_age": lambda e: e.meta["cache_age_h"],
        "source": lambda e: rank[e.meta["source"]],
        "id_mismatch": lambda e: int(e.meta["returned_id"] != e.meta["requested_id"]),
    }
    for name, f in features.items():
        auc = _auc([f(e) for e in faulty], [f(e) for e in clean])
        assert 0.45 < auc < 0.70, (name, auc)


def test_build_is_deterministic():
    a = build_split(synthetic_records(), "train", SEED)
    b = build_split(list(reversed(synthetic_records())), "train", SEED)
    assert [e.to_dict() for e in a] == [e.to_dict() for e in b]
    assert a != build_split(synthetic_records(), "train", SEED + 1)


def test_pools_are_built_from_the_split_only():
    pools = make_pools(synthetic_records(40, 4))
    assert set(pools["problems_by_agency"]) <= set(AGENCY_NAMES)
    assert all(p.split(" problem ")[0] in AGENCY_NAMES for p in pools["problems"])


REAL = Path("data/raw/sample.jsonl")


@pytest.mark.skipif(not REAL.exists(), reason="real snapshot not downloaded")
def test_real_train_split_matches_the_design():
    recs = {json.loads(line)["unique_key"]: json.loads(line) for line in REAL.open()}
    split = json.loads(Path("data/splits.json").read_text())
    eps = build_split([recs[k] for k in split["splits"]["train"]], "train", SEED)
    s = summarize_episodes(eps)
    assert s["episodes"] == 1600 and s["fault_rate"] == pytest.approx(0.3, abs=0.01)
    assert abs(s["status_fault_rate_shown_closed"] - s["status_fault_rate_shown_open"]) < 0.05
    assert 0.02 <= s["undetectable_share"] <= 0.15
