import random
from collections import Counter

import pytest

from trustrl.snapshot import (
    evidence_level,
    fix_text,
    has_personal_data,
    sample_records,
    split_tickets,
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


def test_fix_text_repairs_a_broken_non_breaking_space():
    assert fix_text(latin1_mojibake("vehicle.\u00a0Your request")) == "vehicle. Your request"
    assert fix_text("Administrative Code.\u00c2") == "Administrative Code."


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


@pytest.mark.parametrize(
    "text",
    [
        "NYC Parks performed the work necessary to correct the condition.",
        "The NYC Health Department has responded to your service request.",
    ],
)
def test_agencies_are_found_under_the_names_they_use_in_text(text):
    assert evidence_level(text, "agency") == "informative"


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
        {"unique_key": "4", "agency": "DOT", "status": "Closed", "resolution_description": "N/A"},
    ]
    keys = {r["unique_key"] for r in sample_records(rows, seed=1, agencies=("HPD", "DOT"))}
    assert keys.isdisjoint({"1", "2", "3", "4"})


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


# splitting


SPLIT_AGENCIES = ("HPD", "DOT", "DEP", "DSNY")
SMALL_SIZES = {"train": 80, "val": 16, "iid_test": 40, "heldout_test": 24}


def make_records(n_per_agency=60, n_templates=10):
    recs, key = [], 5000
    for agency in SPLIT_AGENCIES:
        for i in range(n_per_agency):
            key += 1
            recs.append(
                {
                    "unique_key": str(key),
                    "agency": agency,
                    "template_id": f"{agency}-t{i % n_templates}",
                }
            )
    return recs


def small_split(records, seed=3):
    return split_tickets(records, seed=seed, sizes=SMALL_SIZES, unseen_tickets=12)


def test_splits_have_the_right_sizes_and_never_share_a_ticket():
    out = small_split(make_records())
    sizes = {name: len(ks) for name, ks in out["splits"].items()}
    assert sizes == SMALL_SIZES
    all_keys = [k for ks in out["splits"].values() for k in ks] + out["reserve"]
    assert len(all_keys) == len(set(all_keys)) == 240


def test_unseen_templates_appear_only_in_the_iid_test():
    recs = make_records()
    out = small_split(recs)
    template = {r["unique_key"]: r["template_id"] for r in recs}
    unseen = set(out["unseen_templates"])
    for name in ("train", "val", "heldout_test"):
        assert not {template[k] for k in out["splits"][name]} & unseen
    iid_unseen = [k for k in out["splits"]["iid_test"] if template[k] in unseen]
    assert sorted(iid_unseen) == sorted(out["iid_unseen_template"])
    assert len(iid_unseen) == 12


def test_every_agency_keeps_seen_templates_and_loses_at_least_one():
    recs = make_records()
    out = small_split(recs)
    unseen = set(out["unseen_templates"])
    assert len(unseen) == 6  # 15% of 40 templates
    for agency in SPLIT_AGENCIES:
        own = {r["template_id"] for r in recs if r["agency"] == agency}
        assert own & unseen and own - unseen


def test_agencies_are_balanced_inside_each_split():
    recs = make_records()
    agency = {r["unique_key"]: r["agency"] for r in recs}
    out = small_split(recs)
    for name, ks in out["splits"].items():
        counts = Counter(agency[k] for k in ks)
        assert max(counts.values()) - min(counts.values()) <= 1, name


def test_split_is_deterministic_and_seeded():
    recs = make_records()
    shuffled = recs[:]
    random.Random(5).shuffle(shuffled)
    assert small_split(recs) == small_split(shuffled)
    assert small_split(recs)["splits"] != small_split(recs, seed=4)["splits"]


def test_split_fails_loudly_when_records_run_out():
    with pytest.raises(ValueError, match="not enough"):
        small_split(make_records(n_per_agency=20))
