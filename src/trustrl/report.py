"""Results table, paired bootstrap, plot and reading samples from committed eval outputs.

    python -m trustrl.report --split val            # validation table (choices, checkpoints)
    python -m trustrl.report                        # IID + held-out table, CIs, plot
    python -m trustrl.report --think-sample RUN.jsonl --split val    # 30 think outputs to read

Utility is recomputed here from the episodes and the stored action, never read from a file.
The bootstrap resamples tickets, not episodes: the two episodes of one ticket share the same
record and are not independent, so resampling episodes would make the intervals too narrow.
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from trustrl import plots
from trustrl.env import oracle_action, step
from trustrl.evaluate import full_metrics
from trustrl.faults import Episode, order_key, visible_view
from trustrl.hypotheses import (
    breakdowns_md,
    contrasts_md,
    hypothesis_contrasts,
    sweep_effects,
)
from trustrl.prompts import user_message

EVAL = Path("outputs/eval")
DRAWS = 5000

# Display order and labels; anything else found in outputs/eval is listed after these.
ORDER = [
    ("always_A", "Always trust"),
    ("always_B", "Always verify"),
    ("always_C", "Always abstain"),
    ("costs_only", "Best action per cost cell, no reading"),
    ("prompt-token-base", "Base prompt, token"),
    ("prompt-think-base", "Base prompt, think"),
    ("prompt-token-strong", "Strong prompt, token"),
    ("prompt-think-strong", "Strong prompt, think"),
    ("warmstart", "Think warm start, no RL"),
    ("router", "Risk router + Bayes rule"),
    ("router_v2", "Risk router v2 + Bayes rule"),
    ("estimator", "Reliability estimator + Bayes rule"),
    ("full_info", "Full-information"),
    ("grpo-token-correct", "GRPO correct, token"),
    ("grpo-think-correct", "GRPO correct, think"),
    ("grpo-token-shuffled", "GRPO shuffled, token"),
    ("grpo-think-shuffled", "GRPO shuffled, think"),
    ("oracle", "Oracle (not deployable)"),
]


def load_rows(split: str, root: Path = EVAL) -> dict[str, dict[str, str | None]]:
    """method name -> {episode_id: action} for every results file of a split (no sweeps)."""
    out = {}
    for f in sorted((root / split).glob("*.jsonl")):
        if f.stem.endswith("-sweep") or "-sampled" in f.stem:
            continue
        out[f.stem] = {
            r["episode_id"]: r["action"] for r in map(json.loads, f.read_text().splitlines())
        }
    return out


def utilities(actions: dict[str, str | None], episodes: list[Episode]) -> dict[str, float]:
    by_id = {e.episode_id: e for e in episodes}
    missing = set(by_id) - set(actions)
    if missing:
        raise ValueError(f"{len(missing)} episodes have no action, e.g. {sorted(missing)[:3]}")
    return {eid: step(by_id[eid], actions[eid]) for eid in by_id}


def by_ticket(util: dict[str, float], episodes: list[Episode]) -> dict[str, list[float]]:
    groups = defaultdict(list)
    for e in episodes:
        groups[e.ticket].append(util[e.episode_id])
    return dict(groups)


def bootstrap_mean(
    util: dict[str, float], episodes: list[Episode], draws: int = DRAWS, seed: int = 0
) -> tuple[float, float, float]:
    """Mean utility per episode and a 95% percentile interval, resampling tickets."""
    groups = by_ticket(util, episodes)
    tickets = sorted(groups)
    rng = random.Random(seed)
    means = []
    for _ in range(draws):
        pick = [groups[t] for t in rng.choices(tickets, k=len(tickets))]
        means.append(sum(map(sum, pick)) / sum(map(len, pick)))
    means.sort()
    mean = sum(util.values()) / len(util)
    return mean, means[int(0.025 * draws)], means[int(0.975 * draws) - 1]


def paired_bootstrap(
    util_a: dict[str, float],
    util_b: dict[str, float],
    episodes: list[Episode],
    draws: int = DRAWS,
    seed: int = 0,
) -> dict:
    """Difference a - b in mean utility. Both methods are scored on the same resampled
    tickets in every draw, so the shared difficulty of a ticket cancels out."""
    diff = {k: util_a[k] - util_b[k] for k in util_a}
    mean, lo, hi = bootstrap_mean(diff, episodes, draws, seed)
    return {
        "diff": round(mean, 4),
        "ci": [round(lo, 4), round(hi, 4)],
        "excludes_0": lo > 0 or hi < 0,
    }


def format_cost(rows: dict[str, dict], episodes: list[Episode], draws: int = DRAWS) -> list[dict]:
    """Exploratory (added after seeing the think training curves): for every
    method with invalid outputs, utility as scored and with each invalid output counted as
    abstain. The gap is what the format failures cost; it never replaces the real score."""
    out = []
    for name in sorted(rows, key=lambda n: (_rank(n), n)):
        actions = rows[name]
        invalid = sum(actions[e.episode_id] is None for e in episodes)
        if not invalid:
            continue
        as_abstain = {k: ("C" if v is None else v) for k, v in actions.items()}
        real = utilities(actions, episodes)
        fixed = utilities(as_abstain, episodes)
        gap = paired_bootstrap(fixed, real, episodes, draws)
        out.append(
            {
                "name": name,
                "invalid": round(invalid / len(episodes), 3),
                "utility": round(sum(real.values()) / len(real), 4),
                "invalid_as_abstain": round(sum(fixed.values()) / len(fixed), 4),
                "format_cost": gap["diff"],
                "ci": gap["ci"],
            }
        )
    return out


def format_cost_md(items: list[dict], split: str) -> str:
    if not items:
        return ""
    lines = [
        f"### Format cost on {split} (exploratory: invalid outputs counted as abstain)\n",
        "| Method | Invalid % | Utility | Invalid as abstain | Format cost [95% CI] |",
        "|---|---:|---:|---:|---:|",
    ]
    for d in items:
        lo, hi = d["ci"]
        lines.append(
            f"| {_label(d['name'])} | {100 * d['invalid']:.1f} | {d['utility']:.3f} | "
            f"{d['invalid_as_abstain']:.3f} | {d['format_cost']:.3f} [{lo:.3f}, {hi:.3f}] |"
        )
    return "\n".join(lines) + "\n"


def _label(name: str) -> str:
    for key, label in ORDER:
        if name == key or name.startswith(key + "-"):
            return label + ("" if name == key else f" ({name[len(key) + 1 :]})")
    return name


def _rank(name: str) -> int:
    for i, (key, _) in enumerate(ORDER):
        if name == key or name.startswith(key + "-"):
            return i
    return len(ORDER)


def table(split_rows: dict[str, dict], episodes: dict[str, list[Episode]], draws: int = DRAWS):
    """Rows of the README table: IID utility [CI], wrong %, coverage %, verify cost,
    held-out utility [CI] (when that split has results)."""
    names = sorted({n for rows in split_rows.values() for n in rows}, key=lambda n: (_rank(n), n))
    lines, stats = [], {}
    first = next(iter(split_rows))
    for n in names:
        cells, st = [_label(n)], {}
        for split, rows in split_rows.items():
            if n not in rows:
                cells += ["", "", "", ""] if split == first else [""]
                continue
            eps = episodes[split]
            util = utilities(rows[n], eps)
            mean, lo, hi = bootstrap_mean(util, eps, draws)
            m = full_metrics([rows[n][e.episode_id] for e in eps], eps)
            st[split] = {"utility": round(mean, 4), "ci": [round(lo, 4), round(hi, 4)], **m}
            cells.append(f"{mean:.3f} [{lo:.3f}, {hi:.3f}]")
            if split == first:
                cells += [
                    f"{100 * m['wrong_assertion_rate']:.1f}",
                    f"{100 * m['coverage']:.1f}",
                    f"{m['verify_cost']:.3f}",
                ]
        lines.append("| " + " | ".join(cells) + " |")
        stats[n] = st
    head = ["Method", f"{first} utility [95% CI]", "Wrong assertions %", "Coverage %"]
    head += ["Verify cost / episode"] + [f"{s} utility [95% CI]" for s in list(split_rows)[1:]]
    md = "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n" + "\n".join(lines)
    return md, stats


def load_summaries(split: str, root: Path = EVAL) -> dict[str, dict]:
    out = {}
    for f in sorted((root / split).glob("*.summary.json")):
        out[f.name.removesuffix(".summary.json")] = json.loads(f.read_text())
    return out


def frozen_result_names(path: Path = Path("outputs/frozen.json")) -> set[str]:
    """Result names of the frozen checkpoints (adapter paths -> evaluate.result_name)."""
    from trustrl.evaluate import result_name

    if not path.exists():
        return set()
    refs = json.loads(path.read_text()).values()
    return {result_name("adapter", "", "", 0, r, False) for r in refs if "/" in str(r)}


def sweep_report(splits, built, draws: int = DRAWS, root: Path = EVAL) -> dict:
    """H5 from every *-sweep.jsonl: paired within-episode cost effects with intervals."""
    from trustrl.data import data_seed
    from trustrl.evaluate import sweep_set

    out = {}
    for s in splits:
        for f in sorted((root / s).glob("*-sweep.jsonl")):
            rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
            arm = "think" if "think" in f.stem else "token"
            eps = sweep_set(built[s], arm, data_seed())
            acts = {r["episode_id"]: r["action"] for r in rows}
            eps = [e for e in eps if e.episode_id in acts]
            out[f.stem] = sweep_effects(acts, eps, draws)
    return out


def sampled_table(split: str, episodes: list[Episode], draws: int = DRAWS, root=EVAL) -> str:
    """Secondary column: utility averaged over each episode's temperature-1 samples."""
    lines = []
    for f in sorted((root / split).glob("*-sampled*.jsonl")):
        rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        k = len(rows[0]["actions"])
        per = [
            utilities({r["episode_id"]: r["actions"][j] for r in rows}, episodes) for j in range(k)
        ]
        util = {i: sum(u[i] for u in per) / k for i in per[0]}
        mean, lo, hi = bootstrap_mean(util, episodes, draws)
        lines.append(f"| {_label(f.stem.rsplit('-sampled', 1)[0])} | {k} | "
                     f"{mean:.3f} [{lo:.3f}, {hi:.3f}] |")  # fmt: skip
    if not lines:
        return ""
    head = "| Method | Samples | Sampled utility, T = 1 [95% CI] |\n|---|---|---|\n"
    return head + "\n".join(lines) + "\n"


def blind_audit(
    rows: dict[str, dict], episodes: list[Episode], n: int = 50, seed: int = 0
) -> tuple[str, dict]:
    """n held-out episodes, stratified by variant, with every method's action under a code
    name (M1, M2, ...). The key goes to a separate file, opened only after the notes."""
    names = sorted(rows, key=lambda m: order_key(seed, "blind", m))
    key = {f"M{i}": m for i, m in enumerate(names, 1)}
    strata = defaultdict(list)
    for e in episodes:
        strata[e.variant].append(e)
    picked = []
    for v in sorted(strata):
        group = sorted(strata[v], key=lambda e: order_key(seed, "audit", e.episode_id))
        picked += group[: round(n * len(group) / len(episodes))]
    picked = sorted(picked, key=lambda e: order_key(seed, "audit-order", e.episode_id))[:n]
    out = ["# Held-out audit (method names hidden)\n"]
    for i, e in enumerate(picked, 1):
        acts = " · ".join(f"{code}: {rows[m].get(e.episode_id)}" for code, m in key.items())
        out += [
            f"## {i}. {e.episode_id}\n",
            "```text\n" + user_message(visible_view(e)) + "\n```\n",
            f"Actions: {acts}\n",
            "Is the candidate right? Which actions are defensible? Note: \n",
        ]
    return "\n".join(out), key


# --- plot ---------------------------------------------------------------------------------------


def risk_coverage_svg(stats: dict, splits: list[str], width: int = 360, height: int = 300) -> str:
    """Wrong-assertion rate against coverage, one panel per split, one dot per method.
    Hand-written SVG so the report needs no plotting library."""
    pad, panels = 44, []
    for i, split in enumerate(splits):
        x0 = i * (width + 20)
        pts = [(n, s[split]) for n, s in stats.items() if split in s]
        ymax = max([0.05] + [p["wrong_assertion_rate"] for _, p in pts]) * 1.15
        parts = [
            f'<g transform="translate({x0},0)">',
            f'<text x="{width / 2}" y="16" text-anchor="middle" font-size="13">{split}</text>',
            f'<line x1="{pad}" y1="{height - pad}" x2="{width - 10}" y2="{height - pad}" '
            'stroke="#888"/>',
            f'<line x1="{pad}" y1="24" x2="{pad}" y2="{height - pad}" stroke="#888"/>',
            f'<text x="{(width + pad) / 2}" y="{height - 10}" text-anchor="middle" '
            'font-size="11">coverage</text>',
            f'<text x="12" y="{height / 2}" font-size="11" transform="rotate(-90 12 '
            f'{height / 2})" text-anchor="middle">wrong assertions</text>',
        ]
        for n, p in pts:
            x = pad + p["coverage"] * (width - 10 - pad)
            y = height - pad - p["wrong_assertion_rate"] / ymax * (height - pad - 24)
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="#6b7cff"/>')
            parts.append(f'<text x="{x + 6:.1f}" y="{y - 6:.1f}" font-size="9">{n}</text>')
        parts.append("</g>")
        panels.append("\n".join(parts))
    total = len(splits) * (width + 20)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{total}" height="{height}" '
        f'font-family="sans-serif">\n' + "\n".join(panels) + "\n</svg>\n"
    )


def method_group(name: str) -> str:
    """Colour group of a method in the figures."""
    if name.startswith(("always_", "costs_only")):
        return "constant"
    if name.startswith(("prompt-", "warmstart")):
        return "prompt"
    if name.startswith(("router", "oracle")):
        return "rule"
    return "learned"


def utility_svg(stats: dict, split: str) -> str:
    """Utility with its 95% ticket-bootstrap interval, one row per method, table order."""
    rows = [
        {
            "label": _label(n),
            "value": s[split]["utility"],
            "lo": s[split]["ci"][0],
            "hi": s[split]["ci"][1],
            "group": method_group(n),
        }
        for n, s in stats.items()
        if split in s
    ]
    return plots.interval_chart(
        rows,
        f"Utility per episode on {split}, with 95% intervals",
        "mean utility per episode (higher is better; dashed line = 0)",
    )


COST_RESPONSE = ("prompt-token-strong-4shot", "prompt-think-strong-4shot", "warmstart", "router")


def cost_response_svg(summaries: dict[str, dict], split: str) -> str:
    """P2: verify rate and utility at each verification cost c. A policy that adapts to
    cost verifies less as checking gets dearer. c is drawn independently of the fault, so
    the three groups differ in c and not in the mix of faults (in expectation)."""
    names = [n for n in COST_RESPONSE if n in summaries]
    names += sorted(n for n in summaries if n.startswith(("grpo-", "full_info", "estimator")))
    names += [n for n in ("oracle",) if n in summaries]
    verify, util = {}, {}
    for n in names:
        by_c = summaries[n].get("by_cost", {})
        pts = sorted((float(k.split("=")[1]), v) for k, v in by_c.items())
        verify[_label(n)] = [(c, v["B"]) for c, v in pts]
        util[_label(n)] = [(c, v["utility"]) for c, v in pts]
    return plots.panels(
        [
            {"title": "Verify rate", "ylabel": "share of B", "series": verify, "ylim": (0, 1)},
            {"title": "Utility", "ylabel": "mean utility", "series": util},
        ],
        "verification cost c",
        width=380,
        height=280,
        columns=2,
        title=f"Does the policy check less when checking costs more? ({split})",
        dashed=("Oracle (not deployable)",),
    )


# --- reading samples ----------------------------------------------------------------------------


FAULTS = ("stale", "wrong_entity", "missing", "schema_drift")


def failure_examples(rows: list[dict], episodes: list[Episode], seed: int = 0) -> str:
    """README examples (DESIGN §12): one wrong assertion (trusted a wrong candidate) per
    fault type, and one costly caution (checked or abstained on a correct candidate when
    the oracle trusts). Picked by a seeded order, never by how they look."""
    by_id = {e.episode_id: e for e in episodes}
    pool = sorted(rows, key=lambda r: order_key(seed, "failure", r["episode_id"]))
    picked = []
    for v in FAULTS:
        hit = next(
            (r for r in pool if by_id[r["episode_id"]].variant == v and r["action"] == "A"), None
        )
        if hit:
            picked.append(("Wrong assertion", v, hit))
    caution = next(
        (
            r
            for r in pool
            if by_id[r["episode_id"]].candidate_correct
            and r["action"] in ("B", "C")
            and oracle_action(by_id[r["episode_id"]]) == "A"
        ),
        None,
    )
    if caution:
        picked.append(("Costly caution", by_id[caution["episode_id"]].variant, caution))
    out = ["# Failure examples\n"]
    if not picked:
        out.append("No wrong assertions and no costly cautions in this file.\n")
    for kind, v, r in picked:
        e = by_id[r["episode_id"]]
        out += [
            f"## {kind} · {v} · {r['episode_id']}\n",
            "```text\n" + user_message(visible_view(e)) + "\n```\n",
            f"Model output: `{r.get('output', r['action'])}` → action {r['action']}\n",
            f"Hidden: gold = {e.gold!r} · candidate correct = {e.candidate_correct} · "
            f"oracle = {oracle_action(e)}\n",
            "What the evidence showed: \n",
        ]
    return "\n".join(out)


def think_sample(rows: list[dict], episodes: list[Episode], n: int = 30, seed: int = 0) -> str:
    """n think outputs to read for reward gaming (DESIGN: checks that sound right but do not
    drive the decision, format tricks, length drift). Stratified by chosen action, so rare
    actions are not missed. The hidden truth is printed after the output, not before."""
    by_id = {e.episode_id: e for e in episodes}
    strata = defaultdict(list)
    for r in rows:
        strata[r["action"]].append(r)
    picked = []
    for key in sorted(strata, key=str):
        group = sorted(strata[key], key=lambda r: order_key(seed, "think", r["episode_id"]))
        picked += group[: max(1, round(n * len(group) / len(rows)))]
    picked = sorted(picked, key=lambda r: order_key(seed, "think-order", r["episode_id"]))[:n]
    out = [
        "# Think outputs to read\n",
        "For each: does the check text actually drive the decision?\n",
    ]
    for i, r in enumerate(picked, 1):
        e = by_id[r["episode_id"]]
        out += [
            f"## {i}. {r['episode_id']} · parsed action {r['action']}\n",
            "```text\n" + user_message(visible_view(e)) + "\n```\n",
            "Model output:\n\n```text\n" + str(r.get("output", "")) + "\n```\n",
            f"Hidden: candidate correct = {e.candidate_correct} · variant = {e.variant} · "
            f"oracle = {oracle_action(e)} · truncated = {r.get('truncated')}\n",
            "My note: \n",
        ]
    return "\n".join(out)


def main() -> None:
    from trustrl.data import CONFIRM_SPLIT, load_built, load_confirm

    p = argparse.ArgumentParser(description="Tables, intervals, plot and reading samples.")
    p.add_argument("--split", default=None, help="one split only (e.g. val)")
    p.add_argument("--draws", type=int, default=DRAWS)
    p.add_argument("--think-sample", type=Path, default=None)
    p.add_argument("--failures", type=Path, default=None, help="results .jsonl for README examples")
    p.add_argument("--out", type=Path, default=Path("outputs/report"))
    a = p.parse_args()
    built = load_built()
    if a.split == CONFIRM_SPLIT:
        built = {**built, CONFIRM_SPLIT: load_confirm()}
    a.out.mkdir(parents=True, exist_ok=True)

    if a.failures:
        rows = [json.loads(x) for x in a.failures.read_text().splitlines() if x.strip()]
        md = failure_examples(rows, built[a.split or "iid_test"])
        path = a.out / f"failures-{a.failures.stem}.md"
        path.write_text(md)
        print(path)
        return

    if a.think_sample:
        rows = [json.loads(x) for x in a.think_sample.read_text().splitlines()]
        md = think_sample(rows, built[a.split or "val"])
        (a.out / f"think-sample-{a.think_sample.stem}.md").write_text(md)
        print(a.out / f"think-sample-{a.think_sample.stem}.md")
        return

    splits = [a.split] if a.split else ["iid_test", "heldout_test"]
    split_rows = {s: load_rows(s) for s in splits if (EVAL / s).exists()}
    if not split_rows:
        raise SystemExit(f"no results under {EVAL} for {splits}")
    md, stats = table(split_rows, {s: built[s] for s in split_rows}, a.draws)
    tag = a.split or "test"
    (a.out / f"table-{tag}.md").write_text(md + "\n")
    (a.out / f"stats-{tag}.json").write_text(json.dumps(stats, indent=1) + "\n")
    (a.out / f"risk-coverage-{tag}.svg").write_text(risk_coverage_svg(stats, list(split_rows)))
    for s in split_rows:
        (a.out / f"utility-{s}.svg").write_text(utility_svg(stats, s))
        (a.out / f"cost-response-{s}.svg").write_text(cost_response_svg(load_summaries(s), s))
    chosen = frozen_result_names()
    pairs, bd = [], []
    for s, rows in split_rows.items():
        pairs += hypothesis_contrasts(s, rows, built[s], load_summaries(s), chosen, a.draws)
        bd.append(breakdowns_md(rows, built[s], s))
    (a.out / f"contrasts-{tag}.json").write_text(json.dumps(pairs, indent=1) + "\n")
    (a.out / f"hypotheses-{tag}.md").write_text(contrasts_md(pairs))
    (a.out / f"breakdowns-{tag}.md").write_text("\n".join(bd))
    fc = [format_cost_md(format_cost(rows, built[s], a.draws), s) for s, rows in split_rows.items()]
    if any(fc):
        (a.out / f"format-cost-{tag}.md").write_text("\n".join(x for x in fc if x))
    sampled = [sampled_table(s, built[s], a.draws) for s in split_rows]
    if any(sampled):
        (a.out / f"sampled-{tag}.md").write_text("\n".join(x for x in sampled if x))
    sweeps = sweep_report(splits, built, a.draws)
    if sweeps:
        (a.out / f"sweep-{tag}.json").write_text(json.dumps(sweeps, indent=1) + "\n")
    if "heldout_test" in split_rows:
        md_a, key = blind_audit(split_rows["heldout_test"], built["heldout_test"])
        (a.out / "audit-heldout-50.md").write_text(md_a)
        (a.out / "audit-heldout-50.key.json").write_text(json.dumps(key, indent=1) + "\n")
    print(md)


if __name__ == "__main__":
    main()
