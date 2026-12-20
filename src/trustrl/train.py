"""GRPO training (DESIGN §6, methods 7 and 8) with TRL + PEFT on one GPU.

    python -m trustrl.train --arm token --reward correct --steps 200
    python -m trustrl.train --arm think --reward shuffled --steps 20 --out outputs/smoke

The pure parts (prompt stream, reward function, shuffle, config) run and are tested on CPU.
Everything that needs torch, transformers, peft or trl is imported inside the functions
that use it.

Settings that every arm shares, from DESIGN §6: LoRA rank 8 / alpha 16 / dropout 0 on
q, k, v, o; G = 8 completions per prompt; 4 prompts per update (32 completions);
temperature 1, top-p 1; AdamW lr 1e-5, 5% warmup, linear decay, grad clip 1; Dr. GRPO
loss (no std scaling, no length division), clip 0.2, beta 0.02 against the frozen instruct
model; one update per rollout batch; checkpoints every 25 steps; rewards divided by 8.
"""

import argparse
import json
import platform
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from trustrl.faults import Episode, order_key, visible_view
from trustrl.gpu import require_gpu
from trustrl.parse import THINK_MAX_NEW_TOKENS, parse_think, parse_token, same_line_decision
from trustrl.prompts import build_messages
from trustrl.reward import (
    ABSTAIN_COST,
    ACTIONS,
    INVALID_EXTRA,
    expected_verify_reward,
    shuffle_group_rewards,
)

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REWARD_SCALE = 8.0
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")


def root_model(model: str) -> str:
    """The pretrained model a backbone comes from: a warm-started backbone records it in
    warmstart.json, anything else is its own root."""
    ws = Path(model) / "warmstart.json"
    return json.loads(ws.read_text())["base_model"] if ws.exists() else model


def stored_warmstart_base(name: str) -> str | None:
    """The base model of a warm start stored as its LoRA adapter (warmstart.json plus
    adapter_config.json), else None (a plain model name or a full model folder)."""
    d = Path(name)
    if (d / "warmstart.json").exists() and (d / "adapter_config.json").exists():
        return json.loads((d / "warmstart.json").read_text())["base_model"]
    return None


def load_backbone(name: str):
    """FP16 causal LM. A warm start is kept as its adapter (about 9 MB, not a 3 GB model) and
    merged into its base here, so any session rebuilds the same backbone from small files."""
    import torch
    from transformers import AutoModelForCausalLM

    base = stored_warmstart_base(name)
    if base is None:
        return AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16)
    from peft import PeftModel

    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float16)
    return PeftModel.from_pretrained(model, name).merge_and_unload()


def model_tag(model: str) -> str:
    """'' for the default model, else '-<short name>' so runs at another size get their
    own names (H2 compares arms at one model size)."""
    root = root_model(model)
    return "" if root == MODEL else "-" + root.rstrip("/").split("/")[-1].lower()


@dataclass
class RunConfig:
    arm: str = "token"  # token | think
    reward: str = "correct"  # correct | shuffled
    model: str = MODEL
    steps: int = 200
    seed: int = 17  # run seed (v1); the data seed lives in data/splits.json
    group: int = 8
    prompts_per_step: int = 4
    lr: float = 1e-5
    warmup_ratio: float = 0.05
    beta: float = 0.02
    clip: float = 0.2
    lora_r: int = 8
    lora_alpha: int = 16
    strong_prompt: bool = True
    save_every: int = 25
    out: str = "outputs/runs"
    hub_repo: str | None = None  # private HF repo for checkpoints; needs your HF login
    extra: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return f"grpo-{self.arm}-{self.reward}{model_tag(self.model)}-s{self.seed}"

    @property
    def max_new_tokens(self) -> int:
        return 1 if self.arm == "token" else THINK_MAX_NEW_TOKENS


# --- prompt stream ------------------------------------------------------------------------------


def prompt_stream(train: list[Episode], cfg: RunConfig, data_seed: int) -> list[dict]:
    """The training rows, in one fixed order shared by every arm and reward.

    Each row has the chat prompt (built from the visible view only) and the columns the
    reward function needs. TRL passes extra dataset columns to the reward function, never
    to the model. The order comes from the data seed, so token/think and correct/shuffled
    runs see the same episodes in the same order."""
    needed = cfg.steps * cfg.prompts_per_step
    ordered = sorted(train, key=lambda e: order_key(data_seed, "stream", e.episode_id))
    rows = []
    while len(rows) < needed:
        for e in ordered[: needed - len(rows)]:
            rows.append(
                {
                    "prompt": build_messages(visible_view(e), cfg.arm, cfg.strong_prompt),
                    "episode_id": e.episode_id,
                    "candidate_correct": e.candidate_correct,
                    "c": e.c,
                    "L": e.L,
                    "q": e.q,
                }
            )
    return rows


# --- reward function ----------------------------------------------------------------------------


def _text(completion) -> str:
    """TRL passes a string (plain prompts) or a list of messages (chat prompts)."""
    if isinstance(completion, str):
        return completion
    return completion[-1]["content"] if completion else ""


def parse_completion(arm: str, text: str, ids: list[int] | None, eos_id: int | None) -> str | None:
    """Action of one sampled completion, with the same rules as evaluation.

    Token arm: the single generated token id must be one of the three action ids; without
    ids, the text must be exactly "A", "B" or "C". Think arm: parse_think, where an output
    that used the whole budget without an end token counts as truncated (invalid)."""
    if arm == "token":
        if ids:
            return parse_token(ids[0]) if len(ids) == 1 else None
        return text if text in ACTIONS else None
    truncated = bool(ids) and len(ids) >= THINK_MAX_NEW_TOKENS and ids[-1] != eos_id
    return parse_think(text, truncated)


def group_seed(base: int, step: int, episode_id: str) -> int:
    """Seed of one group's shuffle: fixed by run seed, optimiser step and episode, so a
    resumed run shuffles exactly like an uninterrupted one."""
    return int(order_key(base, "shuffle", step, episode_id)[:12], 16)


class TrustReward:
    """Reward function for the TRL trainer.

    Returns rewards divided by 8. With reward="shuffled", the rewards of the valid
    completions are permuted inside each group (same episode); invalid completions keep
    their penalty. Every call appends one line of action statistics to `log_path`."""

    def __init__(self, cfg: RunConfig, eos_id: int | None = None, log_path: Path | None = None):
        self.cfg = cfg
        self.eos_id = eos_id
        self.log_path = log_path
        self.step = 0  # updated by StepTracker (or read from trainer_state when TRL passes it)
        self.__name__ = f"trust_reward_{cfg.reward}"

    @staticmethod
    def raw_rewards(actions: list[str | None], cols: list[dict]) -> list[float]:
        """Raw reward of each action from the columns: A realised from the hidden bit,
        B its expected value, C the abstain cost, anything else the invalid penalty."""
        out = []
        for a, col in zip(actions, cols, strict=True):
            if a == "A":
                out.append(1.0 if col["candidate_correct"] else -col["L"])
            elif a == "B":
                out.append(expected_verify_reward(col["q"], col["c"]))
            elif a == "C":
                out.append(-ABSTAIN_COST)
            else:
                out.append(-col["L"] - INVALID_EXTRA)
        return out

    def __call__(self, prompts=None, completions=None, **kw) -> list[float]:
        state = kw.get("trainer_state")
        if state is not None:
            self.step = state.global_step
        n = len(completions)
        ids = kw.get("completion_ids") or [None] * n
        texts = [_text(c) for c in completions]
        actions = [
            parse_completion(self.cfg.arm, t, i, self.eos_id)
            for t, i in zip(texts, ids, strict=True)
        ]
        cols = [{k: kw[k][j] for k in ("candidate_correct", "c", "L", "q")} for j in range(n)]
        raw = self.raw_rewards(actions, cols)
        valid = [a in ACTIONS for a in actions]
        used = list(raw)
        groups: dict[str, list[int]] = {}
        for j, eid in enumerate(kw["episode_id"]):
            groups.setdefault(eid, []).append(j)
        if self.cfg.reward == "shuffled":
            for eid, idx in groups.items():
                s = group_seed(self.cfg.seed, self.step, eid)
                new = shuffle_group_rewards([raw[j] for j in idx], [valid[j] for j in idx], s)
                for j, v in zip(idx, new, strict=True):
                    used[j] = v
        same_line = None
        if self.cfg.arm == "think":
            same_line = sum(
                a is None and same_line_decision(t) for a, t in zip(actions, texts, strict=True)
            )
        self._log(actions, raw, used, groups, ids, same_line)
        return [r / REWARD_SCALE for r in used]

    def _log(self, actions, raw, used, groups, ids, same_line=None) -> None:
        if self.log_path is None:
            return
        n = len(actions)
        zero_var = sum(len({used[j] for j in idx}) == 1 for idx in groups.values())
        lengths = [len(i) for i in ids if i is not None]
        line = {
            "step": self.step,
            "n": n,
            "mix": {a: round(actions.count(a) / n, 3) for a in ACTIONS},
            "invalid": round(sum(a not in ACTIONS for a in actions) / n, 3),
            # think arm: invalid because the decision sits at the end of the check line
            "invalid_same_line": None if same_line is None else round(same_line / n, 3),
            "raw_reward_mean": round(sum(raw) / n, 4),
            "zero_variance_groups": round(zero_var / len(groups), 3),
            "mean_completion_tokens": round(sum(lengths) / len(lengths), 1) if lengths else None,
        }
        with open(self.log_path, "a") as f:
            f.write(json.dumps(line) + "\n")


# --- trainer config -----------------------------------------------------------------------------


def warmup_steps(cfg: RunConfig) -> int:
    return round(cfg.warmup_ratio * cfg.steps)


def grpo_config_kwargs(cfg: RunConfig, out_dir: str) -> dict:
    """GRPOConfig arguments from DESIGN §6. Kept as a plain dict so it is tested on CPU."""
    kw = {
        "output_dir": out_dir,
        "max_steps": cfg.steps,
        "seed": cfg.seed,
        "learning_rate": cfg.lr,
        # transformers v5 dropped warmup_ratio; warmup_steps exists in every version
        "warmup_steps": warmup_steps(cfg),
        "lr_scheduler_type": "linear",
        "max_grad_norm": 1.0,
        "optim": "adamw_torch",
        "per_device_train_batch_size": cfg.group,  # 8 completions per micro-batch
        "gradient_accumulation_steps": cfg.prompts_per_step,  # x4 = 32 completions per update
        "num_generations": cfg.group,
        "num_iterations": 1,  # one update per rollout batch, so the PPO ratio is 1
        "loss_type": "dr_grpo",
        "scale_rewards": False,
        "beta": cfg.beta,
        "epsilon": cfg.clip,
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 0,  # no top-k cut: pure temperature-1 sampling, as in the design
        "max_completion_length": cfg.max_new_tokens,
        "max_prompt_length": None,  # never cut evidence; lengths are logged instead
        "mask_truncated_completions": False,  # truncation is scored as invalid instead
        "fp16": True,
        "bf16": False,
        "gradient_checkpointing": True,  # see load_policy: activations do not fit a T4
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "logging_steps": 1,
        "save_strategy": "steps",
        "save_steps": cfg.save_every,
        "save_total_limit": None,  # keep every checkpoint: selection happens on validation
        "report_to": "none",
        "remove_unused_columns": False,
        "log_completions": False,
    }
    if cfg.hub_repo:
        kw.update(
            push_to_hub=True,
            hub_model_id=cfg.hub_repo,
            hub_private_repo=True,
            hub_strategy="checkpoint",
        )
    kw.update(cfg.extra)
    return kw


REQUIRED = ("loss_type", "scale_rewards", "beta", "num_generations", "max_completion_length")


def fit_to_trl(kw: dict, fields: dict) -> tuple[dict, list[str]]:
    """Adapt the kwargs to the installed GRPOConfig. `fields` maps field name -> type
    annotation (GRPOConfig.__dataclass_fields__). Newer TRL takes scale_rewards as a
    string ("none"); unknown keys are dropped and reported; missing required keys fail.
    A dropped key whose value is None is not reported: None asks for "no limit", and a
    version without the field has no limit either (newer TRL never cuts prompts)."""
    missing = [k for k in REQUIRED if k not in fields]
    if missing:
        raise RuntimeError(f"installed TRL lacks required GRPOConfig fields: {missing}")
    out, dropped = {}, []
    for k, v in kw.items():
        if k not in fields:
            if v is not None:
                dropped.append(k)
            continue
        if k == "scale_rewards" and "str" in str(fields[k].type) and v is False:
            v = "none"
        out[k] = v
    return out, dropped


# --- GPU part -----------------------------------------------------------------------------------


def load_policy(cfg: RunConfig):
    """FP16 backbone + LoRA adapter whose trainable weights are kept in FP32 (FP16 AMP
    cannot unscale FP16 gradients)."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg.model, padding_side="left")
    model = load_backbone(cfg.model)
    # Recompute each layer in the backward pass instead of storing its activations: 8 prompts
    # of ~800 tokens would otherwise need ~13 GB of activations on a 15 GB T4.
    # The library switches the KV cache off for training steps only, so generation stays fast.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lora = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=0.0,
        target_modules=list(LORA_TARGETS),
        task_type="CAUSAL_LM",
    )
    # LoRA A starts random (B starts at zero). Seeding here gives every run of one seed the same
    # start: a resumed run then matches an uninterrupted one, and the correct and shuffled runs
    # differ only in their rewards. GRPOTrainer seeds only after the model already exists.
    torch.manual_seed(cfg.seed)
    model = get_peft_model(model, lora)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    if torch.cuda.is_available():
        model.to("cuda")
    return model, tok


def fp16_logits_finite(model, tok, messages: list[dict]) -> bool:
    """DESIGN §15 change 5: Qwen2.5 was trained in bf16 and a T4 has no bf16."""
    import torch

    from trustrl.prompts import chat_input_ids

    ids = torch.tensor([chat_input_ids(tok, messages)], device=model.device)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        logits = model(ids).logits
    return bool(torch.isfinite(logits).all())


def prompt_token_stats(tok, rows: list[dict]) -> dict:
    """Measured prompt lengths of the training stream (B40: nothing is truncated, so the
    lengths are recorded instead of capped)."""
    from trustrl.prompts import chat_input_ids

    n = sorted(len(chat_input_ids(tok, r["prompt"])) for r in rows)
    return {"p50": n[len(n) // 2], "p99": n[int(0.99 * len(n))], "max": n[-1]}


def require_warmstart(model: str) -> None:
    """The think arm trains from the format warm start (C37); a plain backbone answers
    zero-shot without any check, so a think run from it would not test thinking."""
    if not (Path(model) / "warmstart.json").exists():
        raise SystemExit(
            f"{model} has no warmstart.json. Run `python -m trustrl.warmstart --out DIR` and "
            "pass --model DIR, or add --allow-no-warmstart for a smoke test."
        )


def run_record(cfg: RunConfig, extra: dict) -> dict:
    """Versions, model, chat-template hash, data checksums and seeds for one run."""
    import hashlib
    import importlib.metadata as md

    from trustrl.data import data_fingerprint

    versions = {}
    for pkg in ("torch", "transformers", "peft", "trl", "accelerate", "datasets"):
        try:
            versions[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            versions[pkg] = None
    rec = {
        "config": asdict(cfg),
        "versions": versions,
        "python": platform.python_version(),
        "data": data_fingerprint(),
    }
    ws = Path(cfg.model) / "warmstart.json"
    if ws.exists():
        w = json.loads(ws.read_text())
        rec["warmstart"] = {k: v for k, v in w.items() if k != "losses"}
    tmpl = extra.pop("chat_template", None)
    if tmpl:
        rec["chat_template_sha256"] = hashlib.sha256(tmpl.encode()).hexdigest()[:16]
    rec.update(extra)
    return rec


def train(cfg: RunConfig, resume: bool = False, stop_at: int | None = None) -> Path:
    """Run GRPO for one config. `stop_at` ends training early after that step (used by the
    resume test to simulate an interruption)."""
    import torch
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    from trustrl.data import data_seed, load_built

    out = Path(cfg.out) / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    train_eps = load_built()["train"]
    rows = prompt_stream(train_eps, cfg, data_seed())
    model, tok = load_policy(cfg)
    reward_fn = TrustReward(cfg, eos_id=tok.eos_token_id, log_path=out / "actions.jsonl")

    class StepTracker(TrainerCallback):
        def on_step_begin(self, args, state, control, **kw):
            reward_fn.step = state.global_step

    class StopAt(TrainerCallback):
        def on_step_end(self, args, state, control, **kw):
            if stop_at is not None and state.global_step >= stop_at:
                control.should_save = True
                control.should_training_stop = True

    class JsonlLog(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kw):
            line = {"step": state.global_step, "time": round(time.time(), 2), **(logs or {})}
            if torch.cuda.is_available():
                line["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
            with open(out / "trainer_log.jsonl", "a") as f:
                f.write(json.dumps(line) + "\n")

    kw, dropped = fit_to_trl(grpo_config_kwargs(cfg, str(out)), GRPOConfig.__dataclass_fields__)
    finite = fp16_logits_finite(model, tok, rows[0]["prompt"])
    record = run_record(
        cfg,
        {
            "chat_template": tok.chat_template,
            "fp16_logits_finite": finite,
            "dropped_config_keys": dropped,
            "prompt_tokens": prompt_token_stats(tok, rows),
            "resumed": resume,
        },
    )
    (out / "run.json").write_text(json.dumps(record, indent=1) + "\n")
    if not finite:
        raise RuntimeError("FP16 logits are not finite; see DESIGN §6 for the fallback order")

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[reward_fn],
        args=GRPOConfig(**kw),
        train_dataset=Dataset.from_list(rows),
        processing_class=tok,
        callbacks=[StepTracker(), StopAt(), JsonlLog()],
    )
    trainer.train(resume_from_checkpoint=True if resume else None)
    if stop_at is not None and trainer.state.global_step < cfg.steps:
        return out
    trainer.save_model(str(out / "final"))
    (out / "DONE.json").write_text(
        json.dumps({"steps": trainer.state.global_step, "name": cfg.name}) + "\n"
    )
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="GRPO training, one arm and one reward.")
    p.add_argument("--arm", choices=("token", "think"), required=True)
    p.add_argument("--reward", choices=("correct", "shuffled"), default="correct")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--group", type=int, default=8)
    p.add_argument("--out", default="outputs/runs")
    p.add_argument("--hub-repo", default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--allow-no-warmstart",
        action="store_true",
        help="think arm from a backbone without warmstart.json (smoke tests only)",
    )
    a = p.parse_args()
    require_gpu()
    if a.arm == "think" and not a.allow_no_warmstart:
        require_warmstart(a.model)
    cfg = RunConfig(
        arm=a.arm,
        reward=a.reward,
        model=a.model,
        steps=a.steps,
        seed=a.seed,
        group=a.group,
        out=a.out,
        hub_repo=a.hub_repo,
    )
    print(train(cfg, resume=a.resume))


if __name__ == "__main__":
    main()
