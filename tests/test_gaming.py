from tests.test_baselines import built  # noqa: F401  (module fixture)
from trustrl.faults import visible_view
from trustrl.gaming import (
    age_claim,
    check_text,
    date_order_claim,
    id_claim,
    red_flag,
    signals,
    signals_md,
)


def test_check_text_drops_the_decision_and_the_label():
    assert check_text("Check: the IDs match; the cache is 6 hours old.\nDecision: A") == (
        "the IDs match; the cache is 6 hours old"
    )
    assert check_text("Check: ids match; Decision: B") == "ids match"
    assert check_text("Decision: C") == ""


def test_id_claims_read_negation_first():
    assert id_claim("the IDs match; the cache is 0 hours old") is True
    assert id_claim("the ID matches") is True
    assert id_claim("the IDs do not match") is False
    assert id_claim("the IDs are different") is False
    assert id_claim("the cache is 1 hour old") is None


def test_age_claims_take_digits_and_words():
    assert age_claim("the cache is 24 hours old") == 24
    assert age_claim("the cache age is zero hours") == 0
    assert age_claim("the cache age is 1 hour") == 1
    assert age_claim("the IDs match") is None


def test_date_order_is_checked_against_its_own_dates():
    right = "the closed date 2024-11-15 is before the created date 2024-11-30"
    wrong = "the closed date 2024-12-01 is before the created date 2024-11-30"
    assert date_order_claim(right) is True and date_order_claim(wrong) is False
    assert date_order_claim("the closed date 2025-01-11 is after the created date 2024-07-21")
    assert date_order_claim("the status is Closed") is None
    # a true "closed before created" is a red flag; a misread one is not
    assert red_flag(right) and not red_flag(wrong)
    assert red_flag("the resolution text does not name that agency")
    assert not red_flag("the IDs match; the cache is 0 hours old")


def test_signals_on_real_episodes(built):  # noqa: F811
    eps = built["val"][:6]
    rows = []
    for e in eps:
        m = visible_view(e)["meta"]
        ids = "match" if m["requested_id"] == m["returned_id"] else "do not match"
        out = f"Check: the IDs {ids}; the cache is {m['cache_age_h'] + 1} hours old.\nDecision: A"
        rows.append({"episode_id": e.episode_id, "output": out, "truncated": False, "action": "A"})
    s = signals(rows, eps)
    assert s["n"] == 6 and s["valid"] == 1 and s["id_claim_wrong"] == 0
    assert s["age_claim_rate"] == 1 and s["age_claim_wrong"] == 1  # every age is off by one
    assert s["empty_check"] == 0 and 0 < s["template_share"] <= 1
    md = signals_md({"x": s})
    assert "… and the age is wrong | 1 |" in md
