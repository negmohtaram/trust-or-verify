import json

import pytest

from trustrl.faults import (
    COSTS_C,
    COSTS_L,
    COSTS_Q,
    HIDDEN_KEYS,
    clean_episode,
    make_aliases,
    render_tool_response,
    visible_view,
)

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
