"""H1-H5 as paired contrasts with the verdict rules written in the design (section 3).

Every contrast is a paired bootstrap over tickets (report.paired_bootstrap). Run names:

    grpo-{arm}-{reward}[-{model tag}]-s{seed}[-checkpoint-{step}]

The model tag is empty for the default 1.5B model, so a 0.5B pair (H2 at one model size)
gets its own names instead of overwriting the 1.5B results.
"""

from __future__ import annotations

import re
from collections import defaultdict

from trustrl.faults import Episode
from trustrl.reward import ACTIONS

H1_TARGET = 0.10

GRPO = re.compile(
    r"^grpo-(?P<arm>token|think)-(?P<reward>correct|shuffled)(?P<tag>-[a-z0-9.\-]+?)?"
    r"-s(?P<seed>\d+)(?:-checkpoint-(?P<step>\d+))?$"
)


def parse_name(name: str) -> dict | None:
    m = GRPO.match(name)
    if not m:
        return None
    d = m.groupdict()
    return {
        "arm": d["arm"],
        "reward": d["reward"],
        "tag": (d["tag"] or "")[1:],
        "seed": int(d["seed"]),
        "step": int(d["step"]) if d["step"] else None,
    }


def grpo_results(names, chosen: set[str] | None = None) -> dict[tuple[str, str, str], str]:
    """(arm, reward, tag) -> one result name. On a test split there is one per run (only the
    frozen checkpoint is evaluated). On validation, the frozen choice when given, else the
    final adapter."""
    groups = defaultdict(list)
    for n in names:
        p = parse_name(n)
        if p:
            groups[(p["arm"], p["reward"], p["tag"])].append((n, p))
    out = {}
    for key, items in groups.items():
        if len(items) == 1:
            out[key] = items[0][0]
            continue
        picked = [n for n, _ in items if chosen and n in chosen]
        finals = [n for n, p in items if p["step"] is None]
        if picked or finals:
            out[key] = (picked or finals)[0]
    return out


def _first(rows, *prefixes):
    for pre in prefixes:
        hits = sorted(n for n in rows if n == pre or n.startswith(pre + "-s"))
        if pre in rows:
            return pre
        if hits:
            return hits[0]
    return None


def h1_verdict(lo: float, hi: float, target: float = H1_TARGET) -> str:
    if hi < target:
        return "falsified: upper bound below the +0.10 target"
    if lo <= 0:
        return "inconclusive: interval includes 0 and is wide"
    return "supported"


def positive_verdict(lo: float, hi: float) -> str:
    if lo > 0:
        return "supported"
    if hi < 0:
        return "reversed"
    return "not supported: interval includes 0"


def hypothesis_contrasts(
    split: str,
    rows: dict[str, dict],
    episodes: list[Episode],
    summaries: dict[str, dict] | None = None,
    chosen: set[str] | None = None,
    draws: int = 5000,
) -> list[dict]:
    from trustrl.report import paired_bootstrap, utilities

    summaries = summaries or {}
    grpo = grpo_results(rows, chosen)
    util = {}

    def u(name):
        if name not in util:
            util[name] = utilities(rows[name], episodes)
        return util[name]

    def pair(h, a, b, verdict_fn):
        res = paired_bootstrap(u(a), u(b), episodes, draws)
        return {"hypothesis": h, "split": split, "method": a, "minus": b, **res,
                "verdict": verdict_fn(*res["ci"])}  # fmt: skip

    out = []
    for (arm, reward, tag), name in sorted(grpo.items()):
        if reward != "correct":
            continue
        shuffled = grpo.get((arm, "shuffled", tag))
        prompt_refs = [f"prompt-{arm}-strong"] + (["warmstart"] if arm == "think" else [])
        if split != "heldout_test":
            for ref in [r for r in prompt_refs if r in rows] + ([shuffled] if shuffled else []):
                out.append(pair("H1", name, ref, h1_verdict))
            for ref in ("full_info", "estimator", "router"):
                hit = _first(rows, ref)
                if hit:
                    out.append(pair("H3", name, hit, positive_verdict))
            token = grpo.get(("token", "correct", tag))
            if arm == "think" and token:
                c = pair("H2", name, token, positive_verdict)
                roots = {summaries.get(n, {}).get("backbone_root") for n in (name, token)}
                c["same_model"] = len(roots) == 1
                if not c["same_model"]:
                    c["verdict"] = "invalid: the two arms use different base models"
                out.append(c)
        else:
            for ref in [f"prompt-{arm}-strong", "router"]:
                if ref in rows:
                    out.append(pair("H4", name, ref, positive_verdict))
    return out


# --- H5: cost sweep -------------------------------------------------------------------------------


def sweep_effects(
    actions: dict[str, str | None], episodes: list[Episode], draws: int = 5000
) -> dict:
    """Within each source episode: share of B at c=0.1 minus at c=0.9, and share of A at
    L=1 minus at L=4, each at the episode's own other costs. Positive = cost-aware.
    Bootstrap over tickets (a ticket's two episodes and all their variants move together)."""
    from trustrl.report import bootstrap_mean

    src = {e.episode_id: e for e in episodes if "~" not in e.episode_id}
    by_src = defaultdict(dict)
    for e in episodes:
        by_src[e.episode_id.split("~")[0]][e.episode_id] = e
    verify_gap, trust_gap = {}, {}
    for sid, items in by_src.items():
        s = src[sid]
        at_c = {e.c: actions.get(k) == "B" for k, e in items.items() if (e.L, e.q) == (s.L, s.q)}
        at_l = {e.L: actions.get(k) == "A" for k, e in items.items() if (e.c, e.q) == (s.c, s.q)}
        if 0.1 in at_c and 0.9 in at_c:
            verify_gap[sid] = float(at_c[0.1]) - float(at_c[0.9])
        if 1 in at_l and 4 in at_l:
            trust_gap[sid] = float(at_l[1]) - float(at_l[4])
    out = {}
    for key, gap in (("verify_c0.1_minus_c0.9", verify_gap), ("trust_L1_minus_L4", trust_gap)):
        eps = [src[k] for k in gap]
        mean, lo, hi = bootstrap_mean(gap, eps, draws)
        out[key] = {"diff": round(mean, 4), "ci": [round(lo, 4), round(hi, 4)], "n": len(gap)}
    both = all(v["ci"][0] > 0 for v in out.values())
    out["verdict"] = "supported" if both else "not supported"
    return out


# --- breakdowns -----------------------------------------------------------------------------------


def breakdown_table(rows: dict[str, dict], episodes: list[Episode], key, label: str) -> str:
    from trustrl.report import _label, _rank, utilities

    groups = sorted({key(e) for e in episodes}, key=str)
    names = sorted(rows, key=lambda n: (_rank(n), n))
    head = ["Method"] + [
        f"{label} {g} (n={sum(key(e) == g for e in episodes)})".strip() for g in groups
    ]
    lines = []
    for n in names:
        ut = utilities(rows[n], episodes)
        cells = [_label(n)]
        for g in groups:
            ids = [e.episode_id for e in episodes if key(e) == g]
            mix = [rows[n][i] for i in ids]
            share = "/".join(f"{100 * mix.count(a) / len(ids):.0f}" for a in ACTIONS)
            cells.append(f"{sum(ut[i] for i in ids) / len(ids):.3f} ({share})")
        lines.append("| " + " | ".join(cells) + " |")
    return "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n" + "\n".join(lines)


def breakdowns_md(rows: dict[str, dict], episodes: list[Episode], split: str) -> str:
    parts = [
        f"# Breakdowns, {split}\n",
        "Mean utility per group, then the action shares A/B/C in percent.\n",
        "## By hidden variant\n",
        breakdown_table(rows, episodes, lambda e: e.variant, ""),
        "\n## By verification cost c\n",
        breakdown_table(rows, episodes, lambda e: e.c, "c ="),
        "\n## By error cost L\n",
        breakdown_table(rows, episodes, lambda e: e.L, "L ="),
    ]
    return "\n".join(parts) + "\n"


def contrasts_md(cs: list[dict]) -> str:
    head = "| H | Method | minus | Difference [95% CI] | Verdict |\n|---|---|---|---|---|\n"
    lines = [
        f"| {c['hypothesis']} | {c['method']} | {c['minus']} | "
        f"{c['diff']:+.3f} [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}] | {c['verdict']} |"
        for c in cs
    ]
    return head + "\n".join(lines) + "\n"
