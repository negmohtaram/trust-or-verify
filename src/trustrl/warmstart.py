"""Format-only warm start for the think arm.

Zero-shot, the base model ignores the instruction to write a check and answers with
"Decision: A" alone (about 3 tokens), so a think arm trained from it would not think.
This step teaches the format and nothing else:

    target = visible_check(view) + "\\nDecision:"

The check line is built from visible fields only, and the target stops before the action
letter, so no label, correctness bit or reward reaches the model. The letter after
"Decision:" stays the model's own choice. The adapter is merged into the backbone, and both
think runs (correct and shuffled) start from the merged model, which is also their KL
reference.

    python -m trustrl.warmstart --out outputs/warmstart
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from trustrl.faults import Episode, order_key, visible_view
from trustrl.prompts import build_messages, chat_input_ids, visible_check

N_EXAMPLES = 256
IGNORE = -100


def warmstart_target(e: Episode) -> str:
    return visible_check(visible_view(e)) + "\nDecision:"


def warmstart_examples(train: list[Episode], data_seed: int, n: int = N_EXAMPLES) -> list[dict]:
    """n training episodes in their own seeded order: think-arm strong prompt + target."""
    ordered = sorted(train, key=lambda e: order_key(data_seed, "warmstart", e.episode_id))
    return [
        {
            "episode_id": e.episode_id,
            "prompt": build_messages(visible_view(e), "think", True),
            "target": warmstart_target(e),
        }
        for e in ordered[:n]
    ]


def masked_example(prompt_ids: list[int], target_ids: list[int]) -> tuple[list[int], list[int]]:
    """input ids and labels; the loss sees only the target tokens."""
    return prompt_ids + target_ids, [IGNORE] * len(prompt_ids) + target_ids


def pad_batch(pairs: list[tuple[list[int], list[int]]], pad_id: int):
    """Right padding: (input_ids, labels, attention_mask) as lists of equal length."""
    width = max(len(ids) for ids, _ in pairs)
    ids, labels, mask = [], [], []
    for x, y in pairs:
        gap = width - len(x)
        ids.append(x + [pad_id] * gap)
        labels.append(y + [IGNORE] * gap)
        mask.append([1] * len(x) + [0] * gap)
    return ids, labels, mask


def train_warmstart(
    out: Path, model_name: str, seed: int = 17, batch: int = 8, epochs: int = 1, lr: float = 1e-4
) -> Path:
    import torch

    from trustrl.data import data_fingerprint, data_seed, load_built
    from trustrl.learners import _batches, _optimiser
    from trustrl.train import RunConfig, load_policy

    torch.manual_seed(seed)
    out.mkdir(parents=True, exist_ok=True)
    examples = warmstart_examples(load_built()["train"], data_seed())
    model, tok = load_policy(RunConfig(arm="think", seed=seed, model=model_name))
    pairs = [
        masked_example(
            chat_input_ids(tok, x["prompt"]),
            list(tok(x["target"], add_special_tokens=False)["input_ids"]),
        )
        for x in examples
    ]
    steps = epochs * math.ceil(len(pairs) / batch)
    params, opt, sched = _optimiser(model, lr, steps)
    scaler = torch.amp.GradScaler("cuda")
    losses = []
    model.train()
    for _ in range(epochs):
        for chunk in _batches(pairs, batch):
            ids, labels, mask = (
                torch.tensor(t, device=model.device) for t in pad_batch(chunk, tok.pad_token_id)
            )
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(round(float(loss), 4))
    merged = model.merge_and_unload()
    merged = merged.to(torch.float16)
    merged.save_pretrained(str(out))
    tok.save_pretrained(str(out))
    record = {
        "base_model": model_name,
        "n_examples": len(pairs),
        "epochs": epochs,
        "batch": batch,
        "lr": lr,
        "seed": seed,
        "data": data_fingerprint(),
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "losses": losses,
    }
    (out / "warmstart.json").write_text(json.dumps(record, indent=1) + "\n")
    return out


def main() -> None:
    from trustrl.train import MODEL

    p = argparse.ArgumentParser(description="Format-only warm start for the think arm.")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--out", type=Path, default=Path("outputs/warmstart"))
    a = p.parse_args()
    print(train_warmstart(a.out, a.model, seed=a.seed, epochs=a.epochs))


if __name__ == "__main__":
    main()
