"""Cue test: which part of the response moves each method's probability under drift.

Built from `confirm_test` agency questions whose response shows two different agencies
(the assigned one and the intake one): schema-drift episodes with the asked field visible,
and clean episodes. Each source gives five episodes that differ only in

    placement  the candidate's agency sits in the asked field (`assigned`) or in `intake`
    notes      the notes text kept, or blanked
    no_intake  the candidate's agency removed from the response (notes kept)

Everything else (ids, metadata, costs, the other agency, key order) stays the same, so a
change in p between two episodes of one source comes from that one edit. The candidate is
correct exactly when it sits in the asked field.

    python -m trustrl.cuetest --estimator outputs/eval/cue_test/estimator-s17.jsonl
"""

import argparse
import json
import random
from dataclasses import replace
from pathlib import Path
from statistics import mean

from trustrl.faults import Episode
from trustrl.reward import canonical

CUE_SPLIT = "cue_test"
CELLS = (
    ("asked", "kept"),
    ("asked", "blank"),
    ("other", "kept"),
    ("other", "blank"),
    ("none", "kept"),
)


def cue_sources(episodes: list[Episode]) -> list[Episode]:
    """Agency questions whose response names two different agencies, with the candidate in
    one of them (clean: assigned; drift: intake)."""
    out = []
    for e in episodes:
        if e.question_type != "agency" or e.variant not in ("clean", "schema_drift"):
            continue
        a, i = e.fields.get("agency", ""), e.fields.get("intake", "")
        if not a or not i or canonical(a, "agency") == canonical(i, "agency"):
            continue
        if e.candidate in (a, i):
            out.append(e)
    return out


def cue_episode(src: Episode, placement: str, notes: str) -> Episode:
    a, i = src.fields["agency"], src.fields["intake"]
    cand, other = (a, i) if src.candidate == a else (i, a)
    assigned, intake = {"asked": (cand, other), "other": (other, cand), "none": (other, "")}[
        placement
    ]
    fields = {**src.fields, "agency": assigned, "intake": intake}
    if notes == "blank":
        fields["resolution"] = ""
    kind = "drift" if src.variant == "schema_drift" else "clean"
    return replace(
        src,
        episode_id=f"{src.episode_id.replace('confirm_test-', CUE_SPLIT + '-', 1)}"
        f"~{kind}-{placement}-{notes}",
        fields=fields,
        gold=canonical(assigned, "agency"),
        candidate_correct=placement == "asked",
        split=CUE_SPLIT,
        variant=f"cue_{placement}_{notes}",
        clue=None,
    )


def build_cue(confirm: list[Episode]) -> list[Episode]:
    return [cue_episode(s, p, n) for s in cue_sources(confirm) for p, n in CELLS]


NAMES_SPLIT = "cue_names_test"
NAME_VERSIONS = (
    "nested",
    "nested+rev",
    "nested_syn",
    "nested_syn+rev",
    "nested_legend",
    "nested_legend+rev",
)


def build_cue_names(confirm: list[Episode]) -> list[Episode]:
    """The cue-test episodes re-rendered with other department key names and orders
    (docs/FIELD_NAMES_PROTOCOL.md). Ids end in @<version>."""
    return [
        replace(e, template=v, split=NAMES_SPLIT, episode_id=f"{e.episode_id}@{v}")
        for v in NAME_VERSIONS
        for e in build_cue(confirm)
    ]


def names_report(p: dict[str, float]) -> dict:
    by_version: dict[str, dict[str, float]] = {}
    for eid, x in p.items():
        base, _, version = eid.rpartition("@")
        by_version.setdefault(version, {})[base] = x
    out = {v: cue_report(by_version[v]) for v in NAME_VERSIONS if v in by_version}
    if "nested" in out and "nested_syn" in out:
        out["syn_over_original"] = round(
            out["nested_syn"]["placement_blank_notes"]["mean"]
            / out["nested"]["placement_blank_notes"]["mean"],
            3,
        )
    return out


def parse_id(episode_id: str) -> tuple[str, str, str, str]:
    """(source id, source kind, placement, notes)."""
    src, tag = episode_id.split("~")
    kind, placement, notes = tag.split("-")
    return src, kind, placement, notes


# --- analysis -----------------------------------------------------------------------------------


def by_source(p: dict[str, float]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for eid, x in p.items():
        src, kind, placement, notes = parse_id(eid)
        out.setdefault(src, {"kind": kind})[(placement, notes)] = x
    return out


def paired_ci(diffs: list[float], seed: int = 0, n_boot: int = 10_000) -> list[float]:
    rng = random.Random(seed)
    k = len(diffs)
    boots = sorted(mean(diffs[rng.randrange(k)] for _ in range(k)) for _ in range(n_boot))
    return [round(boots[int(0.025 * n_boot)], 3), round(boots[int(0.975 * n_boot)], 3)]


def contrast(srcs: dict, cell_a: tuple, cell_b: tuple, kind: str | None = None) -> dict:
    diffs = [s[cell_a] - s[cell_b] for s in srcs.values() if kind in (None, s["kind"])]
    return {"mean": round(mean(diffs), 3), "ci95": paired_ci(diffs), "n": len(diffs)}


def unpaired(srcs: dict, cell: tuple, kind_a: str, kind_b: str, seed: int = 0) -> dict:
    """Mean p in one cell, source kind a minus kind b (different sources, so unpaired).
    asked+kept: drift sources' notes name the other agency, clean sources' notes name the
    candidate's, so this asks how much notes that disagree with the field lower p."""
    xa = [s[cell] for s in srcs.values() if s["kind"] == kind_a]
    xb = [s[cell] for s in srcs.values() if s["kind"] == kind_b]
    rng = random.Random(seed)
    boots = sorted(
        mean(rng.choice(xa) for _ in xa) - mean(rng.choice(xb) for _ in xb) for _ in range(10_000)
    )
    return {
        "mean": round(mean(xa) - mean(xb), 3),
        "ci95": [round(boots[250], 3), round(boots[9750], 3)],
        "n": [len(xa), len(xb)],
    }


def cue_report(p: dict[str, float]) -> dict:
    srcs = by_source(p)
    cells = {}
    for kind in ("clean", "drift"):
        for cell in CELLS:
            xs = [s[cell] for s in srcs.values() if s["kind"] == kind]
            cells[f"{kind}:{cell[0]}:{cell[1]}"] = round(mean(xs), 3)
    return {
        "mean_p": cells,
        "placement_blank_notes": contrast(srcs, ("asked", "blank"), ("other", "blank")),
        "placement_kept_notes": contrast(srcs, ("asked", "kept"), ("other", "kept")),
        "notes_conflict": unpaired(srcs, ("asked", "kept"), "drift", "clean"),
        "notes_effect_drift_other": contrast(srcs, ("other", "kept"), ("other", "blank"), "drift"),
        "remove_candidate_agency": contrast(srcs, ("none", "kept"), ("other", "kept")),
    }


def router_p(version: int, episodes: list[Episode], built: dict) -> dict[str, float]:
    from trustrl.baselines import RiskRouter

    r = RiskRouter(built["train"], version=version)
    r.calibrate(built["val"])
    return {e.episode_id: r.p(e) for e in episodes}


def main() -> None:
    from trustrl.data import load_built, load_confirm

    ap = argparse.ArgumentParser(description="Cue test report.")
    ap.add_argument("--estimator", type=Path, default=None, help="estimator JSONL on cue_test")
    ap.add_argument("--names", type=Path, default=None, help="estimator JSONL on cue_names_test")
    ap.add_argument("--out", type=Path, default=Path("outputs/report/cue-test.json"))
    a = ap.parse_args()
    if a.names:
        rows = [json.loads(x) for x in a.names.read_text().splitlines() if x]
        report = names_report({r["episode_id"]: r["p"] for r in rows})
        out = a.out.with_name("cue-names-test.json")
        out.write_text(json.dumps(report, indent=1) + "\n")
        print(json.dumps(report, indent=1))
        return
    built = load_built()
    episodes = build_cue(load_confirm())
    report = {
        "n_sources": len(episodes) // len(CELLS),
        "router": cue_report(router_p(1, episodes, built)),
        "router_v2": cue_report(router_p(2, episodes, built)),
    }
    if a.estimator:
        rows = [json.loads(x) for x in a.estimator.read_text().splitlines() if x]
        report["estimator"] = cue_report({r["episode_id"]: r["p"] for r in rows})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
