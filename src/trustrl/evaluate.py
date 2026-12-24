"""One evaluation adapter and one metric set for every method (DESIGN §8.3).

    python -m trustrl.evaluate --method router --split val
    python -m trustrl.evaluate --method adapter --arm think --adapter RUN/final --split val
    python -m trustrl.evaluate --method estimator --adapter RUN/final --split val
    python -m trustrl.evaluate --method adapter --arm token --adapter ... --split iid_test --sweep

Every method writes one JSONL row per episode (episode id, ticket, action, and the raw
output for LLM methods) plus a summary. Utility is never read back from these files:
report.py recomputes it from the episodes, so a wrong number cannot hide in a stored field.

Test splits are refused for LLM methods until outputs/frozen.json names the exact adapter or
prompt (chosen on validation). This keeps the single-test-run rule in code, not memory.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from trustrl.baselines import RiskRouter, costs_only_actions, evaluate
from trustrl.env import cost_sweep, oracle_action, step
from trustrl.faults import Episode, order_key
from trustrl.gpu import require_gpu
from trustrl.reward import ACTIONS

TEST_SPLITS = ("iid_test", "heldout_test", "confirm_test", "cue_test", "cue_names_test")
FROZEN = Path("outputs/frozen.json")
LLM_METHODS = ("prompt", "adapter", "estimator")


# --- metrics ------------------------------------------------------------------------------------


def full_metrics(
    actions: list[str | None], episodes: list[Episode], think_tokens: list[int] | None = None
) -> dict:
    """The DESIGN §8.3 metric set: baselines.evaluate plus the error rate among published
    answers and the mean think length."""
    m = evaluate(actions, episodes)
    trusted = [e for a, e in zip(actions, episodes, strict=True) if a == "A"]
    m["error_among_published"] = (
        round(sum(not e.candidate_correct for e in trusted) / len(trusted), 3) if trusted else None
    )
    if think_tokens:
        m["mean_think_tokens"] = round(sum(think_tokens) / len(think_tokens), 1)
    m["n"] = len(episodes)
    return m


def breakdown(actions: list[str | None], episodes: list[Episode], key) -> dict:
    """Utility and action mix per group (fault type, cost value, ...)."""
    groups = defaultdict(list)
    for a, e in zip(actions, episodes, strict=True):
        groups[key(e)].append((a, e))
    out = {}
    for g, pairs in sorted(groups.items(), key=lambda kv: str(kv[0])):
        acts = [a for a, _ in pairs]
        out[str(g)] = {
            "n": len(pairs),
            "utility": round(sum(step(e, a) for a, e in pairs) / len(pairs), 4),
            **{a: round(acts.count(a) / len(acts), 3) for a in ACTIONS},
        }
    return out


def summarize(actions, episodes, think_tokens=None) -> dict:
    return {
        "metrics": full_metrics(actions, episodes, think_tokens),
        "by_variant": breakdown(actions, episodes, lambda e: e.variant),
        "by_cost": breakdown(actions, episodes, lambda e: f"c={e.c}"),
        "by_error_cost": breakdown(actions, episodes, lambda e: f"L={e.L:g}"),
    }


# --- cost sweep ---------------------------------------------------------------------------------


def stratified_sample(episodes: list[Episode], n: int, seed: int) -> list[Episode]:
    """n episodes with the split's mix of (question type, correct) kept, seeded."""
    strata = defaultdict(list)
    for e in episodes:
        strata[(e.question_type, e.candidate_correct)].append(e)
    picked = []
    for key in sorted(strata, key=str):
        group = sorted(strata[key], key=lambda e: order_key(seed, "sweep", e.episode_id))
        picked += group[: round(n * len(group) / len(episodes))]
    picked = sorted(picked, key=lambda e: order_key(seed, "sweep-order", e.episode_id))
    return picked[:n]


def sweep_set(episodes: list[Episode], arm: str, seed: int) -> list[Episode]:
    """Sources plus their cost-sweep variants: all episodes for the token arm, a stratified
    200 for the think arm (DESIGN §8.3)."""
    sources = episodes if arm == "token" else stratified_sample(episodes, 200, seed)
    out = []
    for e in sources:
        out.append(e)
        out += cost_sweep(e)
    return out


def source_id(episode_id: str) -> str:
    return episode_id.split("~")[0]


def sweep_contrasts(actions: list[str | None], episodes: list[Episode]) -> dict:
    """Paired within each source episode, so the evidence is held fixed.

    verify_by_c: share of B at each verification cost (each at its own L, q).
    trust_by_L: share of A at each error cost (each at its own c, q).
    Expected direction for a cost-aware policy: B falls as c rises; A falls as L rises."""
    by_src = defaultdict(dict)
    for a, e in zip(actions, episodes, strict=True):
        by_src[source_id(e.episode_id)][e.episode_id] = (a, e)
    verify, trust = defaultdict(list), defaultdict(list)
    for items in by_src.values():
        src = next(v for k, v in items.items() if "~" not in k)
        for _k, (a, e) in items.items():
            if e.L == src[1].L and e.q == src[1].q:
                verify[e.c].append(a == "B")
            if e.c == src[1].c and e.q == src[1].q:
                trust[e.L].append(a == "A")
    return {
        "verify_by_c": {str(c): round(sum(v) / len(v), 3) for c, v in sorted(verify.items())},
        "trust_by_L": {f"{L:g}": round(sum(v) / len(v), 3) for L, v in sorted(trust.items())},
        "sources": len(by_src),
    }


# --- checkpoint choice and freezing -------------------------------------------------------------


def select_checkpoint(val_utility: dict[int, float]) -> int:
    """Best validation utility; a tie goes to the earlier step (less training)."""
    return max(sorted(val_utility), key=lambda s: (val_utility[s], -s))


def check_frozen(method: str, split: str, ref: str, frozen_path: Path = FROZEN) -> None:
    if method not in LLM_METHODS or split not in TEST_SPLITS:
        return
    frozen = json.loads(frozen_path.read_text()) if frozen_path.exists() else {}
    if ref not in frozen.values():
        raise SystemExit(
            f"{ref} is not in {frozen_path}. Choose it on validation and freeze it before "
            "the single test run."
        )


# --- methods ------------------------------------------------------------------------------------


def cheap_actions(method: str, episodes: list[Episode], built: dict) -> list[str]:
    if method in ("always_A", "always_B", "always_C"):
        return [method[-1]] * len(episodes)
    if method == "oracle":
        return [oracle_action(e) for e in episodes]
    if method == "costs_only":
        return costs_only_actions(built["train"], episodes)
    if method in ("router", "router_v2"):
        router = RiskRouter(built["train"], version=2 if method == "router_v2" else 1)
        router.calibrate(built["val"])
        return [router.act(e) for e in episodes]
    raise ValueError(method)


def result_name(
    method: str, arm: str, prompt: str, shots: int, adapter: str | None, sweep: bool
) -> str:
    """File name of a result, matching the labels in report.py.

    prompt  -> prompt-think-strong, prompt-think-strong-4shot
    adapter -> the run folder (grpo-think-correct-s17), plus the checkpoint if not final
    estimator / full-information -> their run folder (estimator-s17, full_info-s17)"""
    if method in ("adapter", "estimator"):
        path = Path(adapter)
        name = path.parent.name if path.name == "final" else f"{path.parent.name}-{path.name}"
    elif method == "prompt":
        name = f"prompt-{arm}-{prompt}" + (f"-{shots}shot" if shots else "")
    else:
        name = method
    return name + ("-sweep" if sweep else "")


def write(out: Path, name: str, rows: list[dict], summary: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / f"{name}.summary.json").write_text(json.dumps(summary, indent=1) + "\n")


def main() -> None:
    from trustrl.cuetest import CUE_SPLIT, NAMES_SPLIT, build_cue, build_cue_names
    from trustrl.data import CONFIRM_SPLIT, data_seed, load_built, load_confirm

    p = argparse.ArgumentParser(description="Evaluate one method on one split.")
    p.add_argument(
        "--method",
        required=True,
        choices=(
            "always_A",
            "always_B",
            "always_C",
            "costs_only",
            "router_v2",
            "oracle",
            "router",
            *LLM_METHODS,
        ),
    )
    p.add_argument("--split", default="val")
    p.add_argument("--arm", choices=("token", "think"), default="token")
    p.add_argument("--prompt", choices=("base", "strong"), default="strong")
    p.add_argument("--shots", type=int, default=0)
    p.add_argument("--adapter", default=None)
    p.add_argument("--model", default=None, help="backbone (default: the adapter's, else Qwen)")
    p.add_argument("--name", default=None, help="file name for the results (default: derived)")
    p.add_argument("--sweep", action="store_true", help="cost-sweep variants (iid_test)")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument(
        "--samples", type=int, default=0, help="k temperature-1 samples per episode (secondary)"
    )
    p.add_argument("--out", type=Path, default=Path("outputs/eval"))
    a = p.parse_args()
    if a.method in LLM_METHODS:
        require_gpu()

    built, seed = load_built(), data_seed()
    if a.split == CONFIRM_SPLIT:
        built = {**built, CONFIRM_SPLIT: load_confirm()}
    if a.split == CUE_SPLIT:
        built = {**built, CUE_SPLIT: build_cue(load_confirm())}
    if a.split == NAMES_SPLIT:
        built = {**built, NAMES_SPLIT: build_cue_names(load_confirm())}
    episodes = built[a.split][: a.limit or None]
    if a.sweep:
        episodes = sweep_set(episodes, a.arm, seed)
    ref = a.adapter or f"prompt:{a.arm}:{a.prompt}:{a.shots}"
    check_frozen(a.method, a.split, ref)
    name = a.name or result_name(a.method, a.arm, a.prompt, a.shots, a.adapter, a.sweep)
    if a.samples:
        if a.method not in ("prompt", "adapter") or a.sweep:
            raise SystemExit("--samples is for prompt and adapter policies, without --sweep")
        name += f"-sampled{a.samples}"
        rows, summary = run_sampled(a, episodes, built, seed)
        summary = {"name": name, "split": a.split, "ref": ref, **summary}
        write(a.out / a.split, name, rows, summary)
        print(json.dumps(summary["metrics"], indent=1))
        return
    rows_extra, think_tokens, extra = None, None, {}

    if a.method not in LLM_METHODS:
        actions = cheap_actions(a.method, episodes, built)
    elif a.method == "estimator":
        actions, rows_extra, extra = run_estimator(a.adapter, episodes, built, a.model)
    else:
        actions, rows_extra, think_tokens = run_policy(a, episodes, built, seed)

    rows = [
        {"episode_id": e.episode_id, "ticket": e.ticket, "action": act}
        for e, act in zip(episodes, actions, strict=True)
    ]
    if rows_extra:
        for r, x in zip(rows, rows_extra, strict=True):
            r.update(x)
    summary = {
        "name": name,
        "split": a.split,
        "ref": ref,
        "model": a.model,
        "backbone_root": backbone_root(a),
        **summarize(actions, episodes, think_tokens),
    }
    if a.sweep:
        summary["sweep"] = sweep_contrasts(actions, episodes)
    if a.arm == "think" and rows_extra and "output" in rows_extra[0]:
        summary["invalid_kinds"] = invalid_kinds(rows_extra)
    summary.update(extra)
    write(a.out / a.split, name, rows, summary)
    print(json.dumps(summary["metrics"], indent=1))


def run_sampled(a, episodes, built, seed):
    """k temperature-1 samples per episode (DESIGN §8.3, secondary column). Each sample is
    seeded by (episode, k). Metrics pool all k x n decisions."""
    from trustrl.prompt_eval import choose_shots, hf_model_fn, run

    shots = choose_shots(built["train"], a.arm, a.shots, seed) if a.shots else ()
    fn, _ = hf_model_fn(model_name=a.model, adapter=a.adapter)
    per_sample = [
        [r["action"] for r in run(fn, episodes, a.arm, a.prompt == "strong", shots, sample=k)[0]]
        for k in range(a.samples)
    ]
    rows = [
        {"episode_id": e.episode_id, "ticket": e.ticket, "actions": [s[i] for s in per_sample]}
        for i, e in enumerate(episodes)
    ]
    return rows, sampled_summary(rows, episodes)


def sampled_summary(rows: list[dict], episodes: list[Episode]) -> dict:
    k = len(rows[0]["actions"])
    flat = [r["actions"][j] for r in rows for j in range(k)]
    agree = sum(len(set(r["actions"])) == 1 for r in rows) / len(rows)
    return {
        "samples": k,
        "metrics": full_metrics(flat, [e for e in episodes for _ in range(k)]),
        "all_samples_agree": round(agree, 3),
    }


def backbone_root(a) -> str | None:
    """Pretrained model behind an LLM result (H2 checks both arms share it)."""
    if a.method not in LLM_METHODS:
        return None
    from trustrl.prompt_eval import base_model_for
    from trustrl.train import root_model

    return root_model(base_model_for(a.adapter, a.model))


def invalid_kinds(rows: list[dict]) -> dict:
    """Counts of truncated, same_line and other invalid think outputs."""
    from trustrl.parse import invalid_kind

    kinds = [invalid_kind(r["output"], r["truncated"]) for r in rows]
    return {k: kinds.count(k) for k in ("truncated", "same_line", "other")}


def run_policy(a, episodes, built, seed):
    """Prompt baseline or a trained adapter, greedy, through the same parser as training."""
    from trustrl.prompt_eval import choose_shots, hf_model_fn, run

    shots = choose_shots(built["train"], a.arm, a.shots, seed) if a.shots else ()
    fn, tok = hf_model_fn(model_name=a.model, adapter=a.adapter)
    strong = a.prompt == "strong"
    rows, _ = run(fn, episodes, a.arm, strong, shots)
    think_tokens = None
    if a.arm == "think":
        think_tokens = [len(tok.encode(r["output"], add_special_tokens=False)) for r in rows]
    extra = [{"output": r["output"], "truncated": r["truncated"]} for r in rows]
    return [r["action"] for r in rows], extra, think_tokens


def run_estimator(adapter, episodes, built, model_name=None):
    """p from the Yes/No gap, Platt-calibrated on validation, then the Bayes rule."""
    from trustrl.baselines import _sigmoid, fit_platt
    from trustrl.learners import calibration_report, estimator_actions, estimator_logit_gaps
    from trustrl.prompt_eval import load_model

    model, tok = load_model(model_name, adapter)
    z_val = estimator_logit_gaps(model, tok, built["val"])
    a_, b_ = fit_platt(z_val, [int(e.candidate_correct) for e in built["val"]])
    z = estimator_logit_gaps(model, tok, episodes)
    p = [_sigmoid(a_ * zi + b_) for zi in z]
    extra = {
        "platt": {"a": round(a_, 4), "b": round(b_, 4)},
        "calibration": calibration_report(p, episodes),
    }
    return estimator_actions(p, episodes), [{"p": round(x, 4)} for x in p], extra


if __name__ == "__main__":
    main()
