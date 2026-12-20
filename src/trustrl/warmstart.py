"""Format-only warm start for the think arm.

Zero-shot, the base model ignores the instruction to write a check and answers with
"Decision: A" alone (about 3 tokens), so a think arm trained from it would not think.
This step teaches the format and nothing else:

    scored    visible_check(view) + "\\nDecision:"
    unscored  " X"   (X drawn uniformly from A, B, C per episode)
    scored    end-of-turn token

The check line is built from visible fields only, so no label, correctness bit or reward
reaches the model. The letter is random and carries no loss, so the model learns nothing
about which letter to pick; the letter stays its own choice. Version 1 stopped the target at
"Decision:", so nothing taught the model to end its turn after the letter (21 of 300
validation outputs had a broken format that was not a cut-off). Version 2 scores the
end-of-turn token after the letter. Only the adapter is saved (about 9 MB); every think run
and evaluation merges it into the base when it loads (`train.load_backbone`). Both think
runs (correct and shuffled) start from that merged model, which is also their KL reference.

    python -m trustrl.warmstart --out outputs/warmstart
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from trustrl.faults import Episode, order_key, visible_view
from trustrl.gpu import require_gpu
from trustrl.prompts import build_messages, chat_input_ids, visible_check

N_EXAMPLES = 256
IGNORE = -100
VERSION = 2
LETTERS = "ABC"


def warmstart_target(e: Episode) -> str:
    return visible_check(visible_view(e)) + "\nDecision:"


def free_letter(data_seed: int, episode_id: str) -> str:
    """A letter drawn uniformly per episode, unrelated to the episode's label."""
    return LETTERS[int(order_key(data_seed, "warmstart-letter", episode_id), 16) % 3]


def warmstart_examples(train: list[Episode], data_seed: int, n: int = N_EXAMPLES) -> list[dict]:
    """n training episodes in their own seeded order: think-arm strong prompt + target."""
    ordered = sorted(train, key=lambda e: order_key(data_seed, "warmstart", e.episode_id))
    return [
        {
            "episode_id": e.episode_id,
            "prompt": build_messages(visible_view(e), "think", True),
            "target": warmstart_target(e),
            "letter": free_letter(data_seed, e.episode_id),
        }
        for e in ordered[:n]
    ]


def masked_example(
    prompt_ids: list[int],
    target_ids: list[int],
    free_ids: list[int] = (),
    end_ids: list[int] = (),
) -> tuple[list[int], list[int]]:
    """input ids and labels. The loss sees the target and the end tokens; the prompt and the
    free letter are input only."""
    free_ids, end_ids = list(free_ids), list(end_ids)
    ids = prompt_ids + target_ids + free_ids + end_ids
    labels = [IGNORE] * len(prompt_ids) + target_ids + [IGNORE] * len(free_ids) + end_ids
    return ids, labels


def loss_positions(labels: list[int]) -> list[tuple[int, int]]:
    """(position, token) pairs for the loss: the output at position t predicts token t+1, so
    every target token at t+1 is scored from position t. Padding and prompt are skipped."""
    return [(t, labels[t + 1]) for t in range(len(labels) - 1) if labels[t + 1] != IGNORE]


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
    from trustrl.learners import _batches, _optimiser, split_head
    from trustrl.train import RunConfig, load_policy

    torch.manual_seed(seed)
    out.mkdir(parents=True, exist_ok=True)
    examples = warmstart_examples(load_built()["train"], data_seed())
    model, tok = load_policy(RunConfig(arm="think", seed=seed, model=model_name))
    body, head = split_head(model)
    pairs = [
        masked_example(
            chat_input_ids(tok, x["prompt"]),
            list(tok(x["target"], add_special_tokens=False)["input_ids"]),
            list(tok(" " + x["letter"], add_special_tokens=False)["input_ids"]),
            [tok.eos_token_id],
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
            ids, labels, mask = pad_batch(chunk, tok.pad_token_id)
            rows, cols, targets = [], [], []
            for i, lab in enumerate(labels):
                for t, tgt in loss_positions(lab):
                    rows.append(i)
                    cols.append(t)
                    targets.append(tgt)
            dev = model.device
            with torch.autocast("cuda", dtype=torch.float16):
                hidden = body(
                    input_ids=torch.tensor(ids, device=dev),
                    attention_mask=torch.tensor(mask, device=dev),
                ).last_hidden_state
                picked = hidden[torch.tensor(rows, device=dev), torch.tensor(cols, device=dev)]
                logits = head(picked)
            loss = torch.nn.functional.cross_entropy(
                logits.float(), torch.tensor(targets, device=dev)
            )
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(round(float(loss), 4))
    # The adapter alone: a merged 3 GB copy did not survive on a nearly full Drive (Dec 20).
    model.save_pretrained(str(out))
    tok.save_pretrained(str(out))
    letters = [x["letter"] for x in examples]
    record = {
        "version": VERSION,
        "stored_as": "adapter",
        "base_model": model_name,
        "end_token": tok.eos_token,
        "letter_counts": {c: letters.count(c) for c in LETTERS},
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
    require_gpu()
    print(train_warmstart(a.out, a.model, seed=a.seed, epochs=a.epochs))


if __name__ == "__main__":
    main()
