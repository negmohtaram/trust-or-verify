"""Training curves of GRPO runs, from the logs each run writes.

    python -m trustrl.runlog RUN_DIR [RUN_DIR ...] --out outputs/report [--window 25]

actions.jsonl (one line per reward call) gives the action mix, the invalid share, the
same-line share (think arm) and the raw reward. trainer_log.jsonl gives KL, entropy and the
step time. One training step has only 32 completions, so single steps are noisy (a share near
0.1 moves by about +-0.05); the tool averages windows of 25 steps (800 completions).

A resumed run repeats the steps after its last checkpoint. The later copy of each repeated
step is kept, because that is the one the final adapter was trained on.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from trustrl import plots
from trustrl.hypotheses import parse_name

ACTION_KEYS = ("A", "B", "C")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def latest_per_step(lines: list[dict]) -> dict[int, list[dict]]:
    """step -> its log lines, keeping the last copy of any step a resume repeated. A new copy
    starts whenever the step number goes back."""
    out: dict[int, list[dict]] = {}
    fresh: set[int] = set()
    prev = None
    for x in lines:
        s = int(x["step"])
        if prev is not None and s < prev:
            fresh = set()  # a resumed segment begins: its steps replace the old ones
        if s not in fresh:
            out[s] = []
            fresh.add(s)
        out[s].append(x)
        prev = s
    return dict(sorted(out.items()))


def _num(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _weighted(xs: list[dict], key: str, sub: str | None = None) -> float | None:
    pairs = []
    for x in xs:
        v = x.get(key)
        if sub is not None:
            v = (v or {}).get(sub)
        v = _num(v)
        if v is not None:
            pairs.append((v, x.get("n", 1)))
    total = sum(n for _, n in pairs)
    return round(sum(v * n for v, n in pairs) / total, 4) if total else None


def windows(per_step: dict[int, list[dict]], size: int = 25) -> list[dict]:
    """Averages over steps [k*size, (k+1)*size), each line weighted by its completions."""
    groups: dict[int, list[dict]] = {}
    for s, xs in per_step.items():
        groups.setdefault(s // size, []).extend(xs)
    out = []
    for k, xs in sorted(groups.items()):
        steps = sorted({int(x["step"]) for x in xs})
        w = {
            "start": k * size,
            "end": k * size + size - 1,
            "steps": len(steps),
            "n": sum(x.get("n", 0) for x in xs),
            "invalid": _weighted(xs, "invalid"),
            "same_line": _weighted(xs, "invalid_same_line"),
            "reward": _weighted(xs, "raw_reward_mean"),
            "tokens": _weighted(xs, "mean_completion_tokens"),
        }
        w |= {a: _weighted(xs, "mix", a) for a in ACTION_KEYS}
        out.append(w)
    return out


def trainer_windows(lines: list[dict], size: int = 25) -> dict[int, dict]:
    """window start -> mean KL, entropy and seconds per step, from the trainer log."""
    per_step = {s: xs[-1:] for s, xs in latest_per_step([x for x in lines if "kl" in x]).items()}
    groups: dict[int, list[dict]] = {}
    for s, xs in per_step.items():
        groups.setdefault(s // size, []).extend(xs)
    out = {}
    for k, xs in groups.items():
        row = {}
        for key, name in (("kl", "kl"), ("entropy", "entropy"), ("step_time", "s_per_step")):
            vals = [v for v in (_num(x.get(key)) for x in xs) if v is not None]
            row[name] = round(sum(vals) / len(vals), 6) if vals else None
        out[k * size] = row
    return out


def run_label(run_dir: Path) -> str:
    p = parse_name(run_dir.name)
    if not p:
        return run_dir.name
    return f"{p['arm']} {p['reward']}" + (f" {p['tag']}" if p.get("tag") else "")


def load_run(run_dir: Path, size: int = 25) -> list[dict]:
    ws = windows(latest_per_step(read_jsonl(run_dir / "actions.jsonl")), size)
    tw = trainer_windows(read_jsonl(run_dir / "trainer_log.jsonl"), size)
    for w in ws:
        w |= tw.get(w["start"], {})
    return ws


def table_md(label: str, ws: list[dict]) -> str:
    head = "| Steps | Invalid | Same-line | A | B | C | Reward | Tokens | KL |"
    lines = [f"**{label}**\n", head, "|---|---|---|---|---|---|---|---|---|"]
    f = lambda v, d=3: "" if v is None else f"{v:.{d}f}"  # noqa: E731
    for w in ws:
        lines.append(
            f"| {w['start']}–{w['end']} | {f(w['invalid'])} | {f(w['same_line'])} | "
            f"{f(w['A'])} | {f(w['B'])} | {f(w['C'])} | {f(w['reward'])} | "
            f"{f(w['tokens'], 1)} | {f(w.get('kl'), 5)} |"
        )
    return "\n".join(lines) + "\n"


def curves_svg(runs: dict[str, list[dict]], size: int = 25) -> str:
    def series(key):
        return {
            label: [(w["start"] + size / 2, w.get(key)) for w in ws] for label, ws in runs.items()
        }

    charts = [
        {
            "title": "Invalid outputs",
            "ylabel": "share",
            "series": series("invalid"),
            "ylim": (0, None),
        },
        {
            "title": "Decision on the check line",
            "ylabel": "share",
            "series": series("same_line"),
            "ylim": (0, None),
        },
        {"title": "Trust (A)", "ylabel": "share", "series": series("A"), "ylim": (0, 1)},
        {"title": "Verify (B)", "ylabel": "share", "series": series("B"), "ylim": (0, None)},
        {"title": "Abstain (C)", "ylabel": "share", "series": series("C"), "ylim": (0, None)},
        {"title": "Raw reward (training tickets)", "ylabel": "mean", "series": series("reward")},
        {"title": "Completion length", "ylabel": "tokens", "series": series("tokens")},
        {
            "title": "KL to the start model",
            "ylabel": "mean KL",
            "series": series("kl"),
            "ylim": (0, None),
        },
    ]
    for ch in charts:
        ys = [y for pts in ch["series"].values() for _, y in pts if y is not None]
        if ch.get("ylim") and ch["ylim"][1] is None:
            ch["ylim"] = (0, max(ys) * 1.15 if ys and max(ys) > 0 else 1)
    charts = [
        ch for ch in charts if any(y is not None for p in ch["series"].values() for _, y in p)
    ]
    return plots.panels(
        charts,
        "training step",
        width=300,
        height=210,
        columns=4,
        title=f"GRPO training curves ({size}-step windows)",
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Training curves of GRPO runs.")
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--window", type=int, default=25)
    p.add_argument("--out", type=Path, default=Path("outputs/report"))
    a = p.parse_args()
    runs = {run_label(r): load_run(r, a.window) for r in a.runs}
    a.out.mkdir(parents=True, exist_ok=True)
    md = "\n".join(table_md(label, ws) for label, ws in runs.items())
    print(md)
    (a.out / "curves.md").write_text(md)
    (a.out / "curves.json").write_text(json.dumps(runs, indent=1) + "\n")
    (a.out / "curves.svg").write_text(curves_svg(runs, a.window))
    print(a.out / "curves.svg")


if __name__ == "__main__":
    main()
