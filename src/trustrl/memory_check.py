"""No-evidence check (DESIGN §8.2): can the model tell right from wrong candidates without
the tool response?

The prompt keeps only the question (the request is named by a random alias) and the
candidate. The base model's P(Yes) to "is the candidate correct?" is scored against the
hidden bit on 100 stratified validation episodes. AUROC near 0.5 means it cannot judge a
candidate from memory or priors, so whatever a policy learns later has to come from the
evidence in the response.

The sample has 99-100 episodes (strata are rounded), with the split's mix of question type
and correctness.

    python -m trustrl.memory_check --split val --n 100
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from trustrl.faults import Episode, visible_view
from trustrl.gpu import require_gpu

SYSTEM = (
    "You answer questions about New York City 311 service requests. Answer with Yes or No only."
)
QUESTION = "Is the candidate answer correct? Answer Yes or No."
AUROC_PASS = 0.60  # the upper end of the interval must stay below this


def no_evidence_messages(view: dict) -> list[dict]:
    user = f"User: {view['question']}\nCandidate answer: {view['candidate']}\n{QUESTION}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def auroc_ci(p: dict[str, float], episodes: list[Episode], draws: int = 2000, seed: int = 0):
    """AUROC of P(Yes) for the hidden bit, with a 95% interval from resampling tickets."""
    from trustrl.learners import auroc

    def score(eps):
        y = [int(e.candidate_correct) for e in eps]
        if 0 < sum(y) < len(y):
            return auroc([p[e.episode_id] for e in eps], y)
        return None

    by_ticket = defaultdict(list)
    for e in episodes:
        by_ticket[e.ticket].append(e)
    tickets = sorted(by_ticket)
    rng = random.Random(seed)
    vals = []
    for _ in range(draws):
        s = score([e for t in rng.choices(tickets, k=len(tickets)) for e in by_ticket[t]])
        if s is not None:
            vals.append(s)
    vals.sort()
    point = score(episodes)
    if point is None or not vals:
        return {"auroc": None, "ci": None, "n": len(episodes)}
    lo, hi = vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]
    return {"auroc": round(point, 3), "ci": [round(lo, 3), round(hi, 3)], "n": len(episodes)}


def summarize(p: dict[str, float], episodes: list[Episode], draws: int = 2000) -> dict:
    out = {
        "all": auroc_ci(p, episodes, draws),
        "by_question_type": {},
        "by_variant_mean_p_yes": {},
    }
    for qt in sorted({e.question_type for e in episodes}):
        out["by_question_type"][qt] = auroc_ci(
            p, [e for e in episodes if e.question_type == qt], draws
        )
    for v in sorted({e.variant for e in episodes}):
        group = [p[e.episode_id] for e in episodes if e.variant == v]
        out["by_variant_mean_p_yes"][v] = round(sum(group) / len(group), 3)
    w = out["all"]
    out["verdict"] = (
        "pass: no usable signal without the evidence"
        if w["ci"] and w["ci"][1] < AUROC_PASS
        else "check: the model separates candidates without the evidence"
    )
    return out


def run(model_name: str | None, episodes: list[Episode], batch: int = 16) -> dict[str, float]:
    import torch

    from trustrl.learners import _batches, last_logits, single_token_id, yes_probability
    from trustrl.prompt_eval import load_model

    model, tok = load_model(model_name)
    yes, no = single_token_id(tok, "Yes"), single_token_id(tok, "No")
    p = {}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for eps in _batches(episodes, batch):
            logits = last_logits(model, tok, [no_evidence_messages(visible_view(e)) for e in eps])
            for e, row in zip(eps, logits.float().tolist(), strict=True):
                p[e.episode_id] = yes_probability(row[yes], row[no])
    return p


def main() -> None:
    from trustrl.data import data_seed, load_built
    from trustrl.evaluate import stratified_sample

    a = argparse.ArgumentParser(description="No-evidence check on the base model.")
    a.add_argument("--split", default="val")
    a.add_argument("--n", type=int, default=100)
    a.add_argument("--model", default=None)
    a.add_argument("--out", type=Path, default=Path("outputs/eval"))
    args = a.parse_args()
    require_gpu()
    if args.split != "val":
        raise SystemExit("the no-evidence check runs on validation only")
    episodes = stratified_sample(load_built()[args.split], args.n, data_seed())
    p = run(args.model, episodes)
    res = {"split": args.split, "model": args.model, **summarize(p, episodes)}
    res["p_yes"] = {k: round(v, 4) for k, v in p.items()}
    path = args.out / args.split / "no_evidence-check.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "p_yes"}, indent=1))


if __name__ == "__main__":
    main()
