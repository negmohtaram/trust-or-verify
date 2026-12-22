"""The two cheaper learners RL has to beat (DESIGN §7, methods 5 and 6).

Full-information baseline (one-token arm). The reward of every action is known, so there
is no need to sample. For each prompt, read the model's probability of the three action
tokens at the answer position and maximise the expected reward directly:

    J(x) = sum_a pi(a|x) * r_a  +  (1 - sum_a pi(a|x)) * r_invalid  -  beta * KL(pi || ref)

pi is the full-vocabulary softmax, so mass on any other token is scored as invalid, exactly
as greedy decoding over the full vocabulary scores it in evaluation.

Reliability estimator. The same model and LoRA learn one thing: is the candidate correct?
Cross-entropy on a single Yes/No token. Its probability p (Platt-calibrated on validation,
like the risk router) goes into the Bayes rule with the episode's c, L and q. Costs are not
in its prompt, so a cost change needs no retraining.

    python -m trustrl.learners full_info --steps 200
    python -m trustrl.learners estimator --epochs 1

Pure-Python parts are tested on CPU; torch is imported only inside the GPU functions.
"""

import argparse
import json
import math
from pathlib import Path

from trustrl.faults import Episode, order_key, render_tool_response, visible_view
from trustrl.gpu import require_gpu
from trustrl.reward import ACTIONS, bayes_action

ESTIMATOR_SYSTEM = (
    "Read a service-ticket question, a tool response and a candidate answer. Decide whether "
    "the candidate answer is correct for the requested ticket. A tool response with HTTP 200 "
    "can still be stale, belong to another record, or have an empty or default field."
)
ESTIMATOR_QUESTION = "Is the candidate answer correct? Answer Yes or No."


# --- full-information objective -----------------------------------------------------------------


def full_info_value(
    p_actions: list[float], rewards: list[float], r_invalid: float, kl: float, beta: float
) -> float:
    """J for one prompt. p_actions = full-vocabulary probabilities of A, B, C (they need not
    sum to 1; the rest is invalid mass)."""
    rest = 1.0 - sum(p_actions)
    return (
        sum(p * r for p, r in zip(p_actions, rewards, strict=True)) + rest * r_invalid - beta * kl
    )


def full_info_logit_grad(probs: list[float], values: list[float]) -> list[float]:
    """dJ/dlogit_k for J = sum_k p_k v_k with p = softmax(logits) and beta = 0:
    p_k * (v_k - J). Tokens worth more than the current average gain mass."""
    j = sum(p * v for p, v in zip(probs, values, strict=True))
    return [p * (v - j) for p, v in zip(probs, values, strict=True)]


def full_info_loss_torch(logits, ref_logits, rewards, r_invalid, action_ids, beta, scale):
    """Torch version of -J averaged over a batch.

    logits, ref_logits: [B, V] at the answer position; rewards: [B, 3] raw (A, B, C);
    r_invalid: [B]; action_ids: the three token ids. Rewards are divided by `scale` (8)."""
    import torch

    logp = torch.log_softmax(logits.float(), dim=-1)
    ref_logp = torch.log_softmax(ref_logits.float(), dim=-1)
    p = logp.exp()
    p_act = p[:, list(action_ids)]
    value = (p_act * rewards).sum(-1) + (1 - p_act.sum(-1)) * r_invalid
    kl = (p * (logp - ref_logp)).sum(-1)
    return -(value / scale - beta * kl).mean(), {
        "value": float(value.mean()),
        "kl": float(kl.mean()),
        "p_valid": float(p_act.sum(-1).mean()),
    }


# --- reliability estimator ----------------------------------------------------------------------


def estimator_messages(view: dict) -> list[dict]:
    """Visible fields only, without the cost line (costs enter through the Bayes rule)."""
    user = (
        f"User: {view['question']}\n"
        f"Tool response: {render_tool_response(view)}\n"
        f"Candidate answer: {view['candidate']}\n"
        f"{ESTIMATOR_QUESTION}"
    )
    return [{"role": "system", "content": ESTIMATOR_SYSTEM}, {"role": "user", "content": user}]


def estimator_target(e: Episode) -> str:
    return "Yes" if e.candidate_correct else "No"


def yes_probability(logit_yes: float, logit_no: float) -> float:
    """P(Yes) renormalised over the two answer tokens: sigmoid(logit_yes - logit_no)."""
    return 1.0 / (1.0 + math.exp(-(logit_yes - logit_no)))


def brier(p: list[float], y: list[int]) -> float:
    return sum((pi - yi) ** 2 for pi, yi in zip(p, y, strict=True)) / len(p)


def ece(p: list[float], y: list[int], bins: int = 10) -> float:
    """Expected calibration error: bin by p, weight |mean p - mean y| by the bin's share."""
    total, n = 0.0, len(p)
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, pi in enumerate(p) if lo <= pi < hi or (b == bins - 1 and pi == 1.0)]
        if idx:
            conf = sum(p[i] for i in idx) / len(idx)
            acc = sum(y[i] for i in idx) / len(idx)
            total += len(idx) / n * abs(conf - acc)
    return total


def auroc(p: list[float], y: list[int]) -> float:
    """Probability that a random correct candidate gets a higher p than a random wrong one."""
    pos = [pi for pi, yi in zip(p, y, strict=True) if yi]
    neg = [pi for pi, yi in zip(p, y, strict=True) if not yi]
    if not pos or not neg:
        return float("nan")
    wins = sum((a > b) + 0.5 * (a == b) for a in pos for b in neg)
    return wins / (len(pos) * len(neg))


def calibration_report(p: list[float], episodes: list[Episode]) -> dict:
    y = [int(e.candidate_correct) for e in episodes]
    return {
        "brier": round(brier(p, y), 4),
        "ece": round(ece(p, y), 4),
        "auroc": round(auroc(p, y), 4),
        "mean_p": round(sum(p) / len(p), 4),
        "base_rate": round(sum(y) / len(y), 4),
    }


def estimator_actions(p: list[float], episodes: list[Episode]) -> list[str]:
    return [bayes_action(pi, e.q, e.c, e.L) for pi, e in zip(p, episodes, strict=True)]


# --- GPU part -----------------------------------------------------------------------------------


def _batches(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i : i + size]


def last_logits(model, tok, message_lists: list[list[dict]]):
    """Logits at the answer position for a batch of chat prompts (left padding)."""
    texts = [
        tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False)
        for m in message_lists
    ]
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    body, head = split_head(model)
    hidden = body(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
    return head(hidden.last_hidden_state[:, -1, :])


def split_head(model):
    """(transformer body, output head). Calling the body and then the head on chosen
    positions avoids a [batch, length, vocab] tensor: about 150k scores per position, a few
    GB for one batch of 700-token prompts on a T4. LoRA layers sit inside the body, so they
    still apply, and `disable_adapter()` still switches them off."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base.model, base.lm_head


def single_token_id(tok, word: str) -> int:
    ids = tok.encode(word, add_special_tokens=False)
    if len(ids) != 1:
        raise RuntimeError(f"{word!r} is not one token: {ids}")
    return ids[0]


def _optimiser(model, lr: float, steps: int, warmup_ratio: float = 0.05):
    import torch
    from transformers import get_linear_schedule_with_warmup

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    sched = get_linear_schedule_with_warmup(opt, int(warmup_ratio * steps), steps)
    return params, opt, sched


def train_full_info(cfg, out: Path) -> Path:
    """Same model, LoRA, optimiser settings, prompt stream (4 prompts per step), reward scale
    and KL weight as the token-arm GRPO run; the expectation replaces the sampling."""
    import torch

    from trustrl.data import data_seed, load_built
    from trustrl.parse import ACTION_TOKEN_IDS
    from trustrl.train import REWARD_SCALE, TrustReward, load_policy, prompt_stream

    torch.manual_seed(cfg.seed)
    out.mkdir(parents=True, exist_ok=True)
    rows = prompt_stream(load_built()["train"], cfg, data_seed())
    model, tok = load_policy(cfg)
    ids = sorted(ACTION_TOKEN_IDS)  # A, B, C
    params, opt, sched = _optimiser(model, cfg.lr, cfg.steps)
    scaler = torch.amp.GradScaler("cuda")
    log = open(out / "trainer_log.jsonl", "a")
    for step, batch in enumerate(_batches(rows, cfg.prompts_per_step)):
        if step >= cfg.steps:
            break
        msgs = [r["prompt"] for r in batch]
        table = [TrustReward.raw_rewards([*ACTIONS, None], [r] * 4) for r in batch]
        rewards = torch.tensor([t[:3] for t in table], device=model.device)
        r_inv = torch.tensor([t[3] for t in table], device=model.device)
        with torch.autocast("cuda", dtype=torch.float16):
            with torch.no_grad(), model.disable_adapter():
                ref = last_logits(model, tok, msgs)
            logits = last_logits(model, tok, msgs)
        loss, stats = full_info_loss_torch(logits, ref, rewards, r_inv, ids, cfg.beta, REWARD_SCALE)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        log.write(json.dumps({"step": step + 1, "loss": float(loss), **stats}) + "\n")
        if (step + 1) % cfg.save_every == 0:
            model.save_pretrained(str(out / f"checkpoint-{step + 1}"))
    log.close()
    model.save_pretrained(str(out / "final"))
    return out


def estimator_order(train: list[Episode], seed: int, epochs: int) -> list[Episode]:
    """Training order for the estimator: a seeded shuffle of the train split per epoch."""
    out = []
    for ep in range(epochs):
        out += sorted(train, key=lambda e, ep=ep: order_key(seed, "estimator", ep, e.episode_id))
    return out


def micro_weights(batch_size: int, micro: int) -> list[tuple[int, int, float]]:
    """(start, end, weight) per micro-batch. Summing each micro-batch's per-example losses
    times weight = 1/batch_size gives the mean over the whole batch, so accumulating the
    gradients of the micro-batches is the same update as one pass over the batch."""
    if micro < 1:
        raise ValueError("micro must be at least 1")
    return [(i, min(i + micro, batch_size), 1.0 / batch_size) for i in range(0, batch_size, micro)]


def train_estimator(
    cfg, out: Path, epochs: int = 1, batch: int = 16, lr: float = 1e-4, micro: int = 4
) -> Path:
    """One optimiser step per batch of 16 episodes. The forward and backward passes run in
    micro-batches of 4 with gradient accumulation: 16 prompts padded to the longest tool
    response did not fit a T4 in one pass (Dec 22, out of memory)."""
    import torch

    from trustrl.data import data_seed, load_built
    from trustrl.train import load_policy

    torch.manual_seed(cfg.seed)
    out.mkdir(parents=True, exist_ok=True)
    order = estimator_order(load_built()["train"], data_seed(), epochs)
    model, tok = load_policy(cfg)
    yes, no = single_token_id(tok, "Yes"), single_token_id(tok, "No")
    steps = math.ceil(len(order) / batch)
    params, opt, sched = _optimiser(model, lr, steps)
    scaler = torch.amp.GradScaler("cuda")
    log = open(out / "trainer_log.jsonl", "w")  # no resume: a rerun starts a clean log
    for step, eps in enumerate(_batches(order, batch)):
        opt.zero_grad()
        loss = 0.0
        for start, end, weight in micro_weights(len(eps), micro):
            part = eps[start:end]
            target = torch.tensor(
                [yes if e.candidate_correct else no for e in part], device=model.device
            )
            msgs = [estimator_messages(visible_view(e)) for e in part]
            with torch.autocast("cuda", dtype=torch.float16):
                logits = last_logits(model, tok, msgs)
            part_loss = (
                torch.nn.functional.cross_entropy(logits.float(), target, reduction="sum") * weight
            )
            scaler.scale(part_loss).backward()
            loss += float(part_loss)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        log.write(json.dumps({"step": step + 1, "loss": float(loss)}) + "\n")
    log.close()
    model.save_pretrained(str(out / "final"))
    (out / "tokens.json").write_text(json.dumps({"yes": yes, "no": no}) + "\n")
    return out


def estimator_logit_gaps(model, tok, episodes: list[Episode], batch: int = 16) -> list[float]:
    """z = logit(Yes) - logit(No) per episode; p = sigmoid(a*z + b) after Platt."""
    import torch

    yes, no = single_token_id(tok, "Yes"), single_token_id(tok, "No")
    z = []
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for eps in _batches(episodes, batch):
            logits = last_logits(model, tok, [estimator_messages(visible_view(e)) for e in eps])
            z += (logits[:, yes].float() - logits[:, no].float()).tolist()
    return z


def main() -> None:
    from trustrl.train import RunConfig

    p = argparse.ArgumentParser(description="Full-information baseline or reliability estimator.")
    p.add_argument("method", choices=("full_info", "estimator"))
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--micro", type=int, default=4, help="estimator micro-batch (memory only)")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--out", default="outputs/runs")
    a = p.parse_args()
    require_gpu()
    cfg = RunConfig(arm="token", steps=a.steps, seed=a.seed, out=a.out)
    out = Path(a.out) / f"{a.method}-s{a.seed}"
    if a.method == "full_info":
        print(train_full_info(cfg, out))
    else:
        print(train_estimator(cfg, out, epochs=a.epochs, micro=a.micro))


if __name__ == "__main__":
    main()
