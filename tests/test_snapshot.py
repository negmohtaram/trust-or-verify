import random
from collections import Counter

import pytest

from trustrl.snapshot import (
    evidence_level,
    fix_text,
    has_personal_data,
    sample_records,
    template_id,
)

HPD_RESTORED = (
    "The Department of Housing Preservation and Development responded to a complaint of "
    "no heat or hot water and was advised by a tenant in the building that heat and hot "
    "water had been restored."
)
DOT_WEBSITE = (
    "Service Request status for this request is available on the Department of "
    "Transportation’s website. Please click the “Learn More” link below."
)
HPD_DUPLICATE = (
    "The complaint you filed is a duplicate of a condition already reported by another "
    "tenant for a building-wide condition. The original complaint is still open."
)


def latin1_mojibake(s):
    return s.encode("utf-8").decode("latin-1")


def cp1252_mojibake(s):
    return s.encode("utf-8").decode("cp1252", errors="replace")


# fix_text


def test_fix_text_repairs_latin1_mojibake():
    broken = latin1_mojibake("Transportation’s website")
    assert broken != "Transportation's website"
    assert fix_text(broken) == "Transportation's website"


def test_fix_text_repairs_cp1252_mojibake():
    assert fix_text(cp1252_mojibake("Transportation’s")) == "Transportation's"


def test_fix_text_keeps_clean_text_and_tidies_spacing():
    assert fix_text("  Heat   restored.\n") == "Heat restored."
    assert fix_text(HPD_RESTORED) == HPD_RESTORED


# template_id


def test_mojibake_and_clean_copies_share_a_template():
    assert template_id(latin1_mojibake(DOT_WEBSITE)) == template_id(DOT_WEBSITE)


def test_dates_times_and_numbers_do_not_change_the_template():
    a = "Inspected on 03/02/2024 at 10:15 AM, 3 violations issued."
    b = "Inspected on 2024-11-30 at 9:05 pm, 12 violations issued."
    assert template_id(a) == template_id(b)


def test_different_sentences_get_different_templates():
    assert template_id(HPD_RESTORED) != template_id(HPD_DUPLICATE)


# personal data


@pytest.mark.parametrize(
    "text",
    [
        "Contact the tenant at jane.doe@example.com for access.",
        "Caller asked for a callback at (212) 555-0147.",
        "Inspector visited 125 West 34 Street and found no defect.",
    ],
)
def test_personal_data_is_detected(text):
    assert has_personal_data(text)


@pytest.mark.parametrize("text", [HPD_RESTORED, DOT_WEBSITE, HPD_DUPLICATE])
def test_agency_text_is_not_personal_data(text):
    assert not has_personal_data(text)


# evidence level


def test_referral_text_names_the_agency_but_says_nothing_about_status():
    assert evidence_level(DOT_WEBSITE, "agency") == "informative"
    assert evidence_level(DOT_WEBSITE, "status") == "none"
    assert evidence_level(DOT_WEBSITE, "closed_date") == "none"


def test_restored_text_is_evidence_for_status():
    assert evidence_level(HPD_RESTORED, "status") == "informative"


def test_duplicate_and_short_texts_carry_no_status_evidence():
    assert evidence_level(HPD_DUPLICATE, "status") == "none"
    assert evidence_level("Closed.", "status") == "none"


def test_short_agency_abbreviations_need_word_boundaries():
    assert evidence_level("The department reviewed the request.", "agency") == "none"
    assert evidence_level("Referred to DEP for inspection.", "agency") == "informative"


def test_unknown_question_type_is_rejected():
    with pytest.raises(ValueError):
        evidence_level(HPD_RESTORED, "borough")


# sampling

WORDS = ["inspected", "repaired", "cleaned", "towed", "cited", "closed", "visited", "tested"]


def make_rows(agencies=("HPD", "DOT"), n_per_agency=80):
    rows, key = [], 1000
    for agency in agencies:
        for i in range(n_per_agency):
            key += 1
            rows.append(
                {
                    "unique_key": str(key),
                    "agency": agency,
                    "status": "Open" if i % 5 == 0 else "Closed",
                    "resolution_description": (
                        f"The {agency} team {WORDS[i % len(WORDS)]} the site "
                        f"on 0{1 + i % 9}/05/2024."
                    ),
                }
            )
    return rows


def test_sample_respects_quota_template_cap_and_open_share():
    rows = make_rows()
    kwargs = dict(agencies=("HPD", "DOT"), per_agency=20, max_per_template=3)
    sample = sample_records(rows, seed=1, **kwargs)
    by_agency = Counter(r["agency"] for r in sample)
    assert by_agency == {"HPD": 20, "DOT": 20}
    assert max(Counter(r["template_id"] for r in sample).values()) <= 3
    for agency in ("HPD", "DOT"):
        n_open = sum(r["agency"] == agency and r["status"] != "Closed" for r in sample)
        assert 0 < n_open <= 4


def test_sample_does_not_depend_on_input_order():
    rows = make_rows()
    shuffled = rows[:]
    random.Random(7).shuffle(shuffled)
    kwargs = dict(seed=1, agencies=("HPD", "DOT"), per_agency=20, max_per_template=3)
    keys = [r["unique_key"] for r in sample_records(rows, **kwargs)]
    assert keys == [r["unique_key"] for r in sample_records(shuffled, **kwargs)]


def test_a_different_seed_gives_a_different_sample():
    rows = make_rows()
    kwargs = dict(agencies=("HPD", "DOT"), per_agency=20, max_per_template=3)
    a = {r["unique_key"] for r in sample_records(rows, seed=1, **kwargs)}
    b = {r["unique_key"] for r in sample_records(rows, seed=2, **kwargs)}
    assert a != b


def test_sample_drops_personal_data_other_agencies_and_empty_text():
    rows = make_rows(n_per_agency=10)
    rows += [
        {
            "unique_key": "1",
            "agency": "HPD",
            "status": "Closed",
            "resolution_description": "Call the tenant at 212-555-0147.",
        },
        {
            "unique_key": "2",
            "agency": "TLC",
            "status": "Closed",
            "resolution_description": "The TLC reviewed the complaint about the driver.",
        },
        {"unique_key": "3", "agency": "HPD", "status": "Closed", "resolution_description": None},
    ]
    keys = {r["unique_key"] for r in sample_records(rows, seed=1, agencies=("HPD", "DOT"))}
    assert keys.isdisjoint({"1", "2", "3"})


def test_sampled_text_is_cleaned_and_tagged():
    rows = [
        {
            "unique_key": "9",
            "agency": "DOT",
            "status": "Closed",
            "resolution_description": latin1_mojibake(DOT_WEBSITE),
        }
    ]
    (r,) = sample_records(rows, seed=1, agencies=("DOT",), per_agency=1)
    assert "â" not in r["resolution_description"]
    assert r["template_id"] == template_id(DOT_WEBSITE)
