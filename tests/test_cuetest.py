from pathlib import Path

import pytest

from trustrl.cuetest import CELLS, CUE_SPLIT, build_cue, cue_report, parse_id
from trustrl.data import SAMPLE, load_confirm
from trustrl.faults import render_tool_response, visible_view
from trustrl.reward import canonical

pytestmark = pytest.mark.skipif(not Path(SAMPLE).exists(), reason="needs the frozen sample")


def _groups():
    groups = {}
    for e in build_cue(load_confirm()):
        src, _, placement, notes = parse_id(e.episode_id)
        groups.setdefault(src, {})[(placement, notes)] = e
    return groups


def test_five_twins_per_source_with_truth_from_placement():
    groups = _groups()
    assert len(groups) == 353
    for g in groups.values():
        assert set(g) == set(CELLS)
        for (placement, _), e in g.items():
            assert e.split == CUE_SPLIT
            assert e.candidate_correct == (placement == "asked")
            assert (canonical(e.candidate, "agency") == e.gold) == e.candidate_correct


def test_twins_differ_only_in_the_edited_values():
    for g in _groups().values():
        base = g[("asked", "kept")]
        swap = g[("other", "kept")]
        assert {k: v for k, v in base.fields.items() if k not in ("agency", "intake")} == {
            k: v for k, v in swap.fields.items() if k not in ("agency", "intake")
        }
        assert (base.fields["agency"], base.fields["intake"]) == (
            swap.fields["intake"],
            swap.fields["agency"],
        )
        assert (base.c, base.L, base.q, base.meta, base.candidate) == (
            swap.c,
            swap.L,
            swap.q,
            swap.meta,
            swap.candidate,
        )
        assert g[("asked", "blank")].fields["resolution"] == ""
        assert g[("none", "kept")].fields["intake"] == ""
        text = render_tool_response(visible_view(g[("none", "kept")]))
        assert base.candidate not in text.split('"notes"')[0]


def test_report_reads_a_perfect_method_as_fully_placement_driven():
    p = {e.episode_id: float(e.candidate_correct) for e in build_cue(load_confirm())}
    r = cue_report(p)
    assert r["placement_blank_notes"]["mean"] == 1.0
    assert r["remove_candidate_agency"]["mean"] == 0.0


def test_field_name_versions_change_only_the_department_keys():
    import json as _json

    from trustrl.cuetest import NAME_VERSIONS, build_cue_names

    eps = build_cue_names(load_confirm())
    assert len(eps) == 6 * 1765
    by_id = {e.episode_id: e for e in eps}
    base = next(e for e in eps if e.episode_id.endswith("@nested"))
    stem = base.episode_id.rpartition("@")[0]
    keys = {}
    for v in NAME_VERSIONS:
        e = by_id[f"{stem}@{v}"]
        d = _json.loads(render_tool_response(visible_view(e)).split("\n", 1)[1])["ticket"]
        keys[v] = list(d["department"])
        assert list(d["department"].values())[:: -1 if "+rev" in v else 1] == [
            e.fields["agency"] or None,
            e.fields["intake"] or None,
        ]
        assert ("legend" in d) == v.startswith("nested_legend")
        assert (e.candidate, e.candidate_correct, e.fields) == (
            base.candidate,
            base.candidate_correct,
            base.fields,
        )
    assert keys["nested"] == ["assigned", "intake"]
    assert keys["nested_syn+rev"] == ["received_by", "responsible"]
    assert keys["nested_legend"] == ["field_a", "field_b"]


def test_original_nested_rendering_is_unchanged():
    eps = load_confirm()
    text = render_tool_response(visible_view(eps[0]))
    assert '"assigned"' in text and '"intake"' in text and "legend" not in text
