"""Prompt baselines (DESIGN §7 row 4) on a split, with a Hugging Face model. Run on a GPU
(Colab T4); the loop itself is model-agnostic and tested on CPU with a fake model.

    python -m trustrl.prompt_eval --arm token --prompt strong --shots 4

Greedy decoding (do_sample=False), one output per episode. Token arm: one new token over
the full vocabulary. Think arm: up to 128 new tokens; an output that stops at the cap is
truncated (invalid). Writes one JSONL line per episode and a summary with the metrics, the
input-length percentiles and the action-token check.
"""

import argparse
import json
from collections.abc import Callable
from pathlib import Path

from trustrl.baselines import evaluate
from trustrl.env import oracle_action
from trustrl.faults import Episode, build_all, order_key, visible_view
from trustrl.parse import ACTION_TOKEN_IDS, THINK_MAX_NEW_TOKENS, parse_think, parse_token
from trustrl.prompts import build_messages, chat_input_ids, visible_check

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

# model_fn(messages, arm) -> (output, truncated); output is a token id (token arm) or text.
ModelFn = Callable[[list[dict], str], tuple[int | str, bool]]


def shot_answer(e: Episode, arm: str) -> str:
    """Few-shot answer: the oracle action; the think arm adds a Check line built only from
    visible fields (prompts.visible_check)."""
    action = oracle_action(e)
    if arm == "token":
        return action
    return f"{visible_check(visible_view(e))}\nDecision: {action}"


def choose_shots(train: list[Episode], arm: str, k: int, seed: int) -> list[tuple[dict, str]]:
    """k training examples, half clean and half faulty, in a seeded order."""
    order = sorted(train, key=lambda e: order_key(seed, "shots", e.episode_id))
    clean = [e for e in order if e.candidate_correct][: k - k // 2]
    faulty = [e for e in order if not e.candidate_correct][: k // 2]
    picked = sorted(clean + faulty, key=lambda e: order_key(seed, "shot-order", e.episode_id))
    return [(visible_view(e), shot_answer(e, arm)) for e in picked]


def run(
    model_fn: ModelFn,
    episodes: list[Episode],
    arm: str,
    strong: bool,
    shots: list[tuple[dict, str]] = (),
) -> tuple[list[dict], dict]:
    """Decode every episode, parse, score. Returns (per-episode rows, metrics)."""
    rows, actions = [], []
    for e in episodes:
        out, truncated = model_fn(build_messages(visible_view(e), arm, strong, shots), arm)
        action = parse_token(out) if arm == "token" else parse_think(out, truncated)
        actions.append(action)
        rows.append(
            {"episode_id": e.episode_id, "output": out, "truncated": truncated, "action": action}
        )
    return rows, evaluate(actions, episodes)


def base_model_for(adapter: str | None, model_name: str | None = None) -> str:
    """The backbone to load: the one asked for, else the one the adapter was trained on
    (PEFT records it in adapter_config.json; for the think arm that is the warm-started
    model), else the default model."""
    if model_name:
        return model_name
    if adapter:
        cfg = Path(adapter) / "adapter_config.json"
        if cfg.exists():
            base = json.loads(cfg.read_text()).get("base_model_name_or_path")
            if base:
                return base
    return MODEL


def load_model(model_name: str | None = None, adapter: str | None = None):
    """FP16 model on the GPU, with a trained LoRA adapter on top if one is given."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_name = base_model_for(adapter, model_name)
    tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.to("cuda").eval()
    return model, tok


def hf_model_fn(model_name: str | None = None, adapter: str | None = None):
    """Load the model once and return (model_fn, tokenizer). Imports torch lazily."""
    import torch

    model, tok = load_model(model_name, adapter)

    @torch.no_grad()
    def fn(messages, arm):
        ids = torch.tensor([chat_input_ids(tok, messages)], device="cuda")
        cap = 1 if arm == "token" else THINK_MAX_NEW_TOKENS
        out = model.generate(
            ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=cap,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
        new = out[0, ids.shape[1] :].tolist()
        if arm == "token":
            return new[0], False
        truncated = len(new) >= cap and new[-1] != tok.eos_token_id
        return tok.decode(new, skip_special_tokens=True), truncated

    return fn, tok


def input_lengths(tok, episodes: list[Episode], arm: str, strong: bool, shots=()) -> dict:
    lengths = sorted(
        len(chat_input_ids(tok, build_messages(visible_view(e), arm, strong, shots)))
        for e in episodes
    )
    return {
        "p50": lengths[len(lengths) // 2],
        "p99": lengths[int(0.99 * len(lengths))],
        "max": lengths[-1],
    }


def action_token_check(tok) -> dict:
    found = {tok.convert_tokens_to_ids(a): a for a in ("A", "B", "C")}
    return {"expected": ACTION_TOKEN_IDS, "found": found, "ok": found == ACTION_TOKEN_IDS}


def main() -> None:
    p = argparse.ArgumentParser(description="Prompt baselines with greedy decoding.")
    p.add_argument("--arm", choices=("token", "think"), required=True)
    p.add_argument("--prompt", choices=("base", "strong"), default="strong")
    p.add_argument("--shots", type=int, default=0)
    p.add_argument("--split", default="val")
    p.add_argument("--limit", type=int, default=0, help="first N episodes only (smoke)")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--out", type=Path, default=Path("outputs/prompt_eval"))
    args = p.parse_args()

    records = [json.loads(x) for x in Path("data/raw/sample.jsonl").read_text().splitlines() if x]
    splits = json.loads(Path("data/splits.json").read_text())
    built = build_all(records, splits, splits["seed"])
    episodes = built[args.split][: args.limit or None]
    strong = args.prompt == "strong"
    shots = choose_shots(built["train"], args.arm, args.shots, splits["seed"]) if args.shots else ()

    fn, tok = hf_model_fn(args.model)
    rows, metrics = run(fn, episodes, args.arm, strong, shots)
    name = f"{args.split}-{args.arm}-{args.prompt}-{args.shots}shot"
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    summary = {
        "run": name,
        "model": args.model,
        "episodes": len(episodes),
        "metrics": metrics,
        "input_tokens": input_lengths(tok, episodes, args.arm, strong, shots),
        "action_tokens": action_token_check(tok),
    }
    (args.out / f"{name}.summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
