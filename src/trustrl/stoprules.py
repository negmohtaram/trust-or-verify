"""The design's stop rules as code, so a run is judged by numbers, not by eye.

    python -m trustrl.stoprules smoke RUN_DIR [RUN_DIR ...]
    python -m trustrl.stoprules null --split val

smoke (after the 20-step runs):
  format     invalid share at the end of the smoke below 0.2 (valid actions >= 80%)
  signal     zero-variance groups at the end of the smoke at most 0.9
  lengths    think arm: completion lengths are logged (truncation can be detected)
  fp16       backbone logits are finite in FP16
  config     no GRPO setting silently dropped by the installed TRL
  budget     projected time for the full run; think arm over 3 h -> use the 0.5B model

null (on validation, after checkpoint evaluation): for each arm, the correct-reward run
at the evaluated checkpoint nearest to step 120 must beat both the strong prompt and the
shuffled control at the same step by at least 0.05. Otherwise stop adding anything.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

INVALID_MAX = 0.2
ZERO_VAR_MAX = 0.9
THINK_BUDGET_H = 3.0
NULL_STEP = 120
NULL_MARGIN = 0.05
TAIL = 5  # last logged steps averaged, so one noisy batch does not decide


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def tail_mean(lines: list[dict], key: str, n: int = TAIL) -> float | None:
    vals = [x[key] for x in lines if x.get(key) is not None][-n:]
    return sum(vals) / len(vals) if vals else None


def seconds_per_step(trainer_log: list[dict], skip: int = 3) -> float | None:
    """Median wall time per optimiser step, after the first `skip` steps (compilation and
    the first model download make them slow)."""
    pts = sorted(
        {x["step"]: x["time"] for x in trainer_log if "time" in x and x.get("step")}.items()
    )
    pts = [p for p in pts if p[0] > skip]
    rates = sorted(
        (t2 - t1) / (s2 - s1) for (s1, t1), (s2, t2) in zip(pts, pts[1:], strict=False) if s2 > s1
    )
    return rates[len(rates) // 2] if rates else None


def smoke_checks(run_dir: Path, planned_steps: int = 200) -> dict:
    run = json.loads((run_dir / "run.json").read_text())
    arm = run["config"]["arm"]
    actions = read_jsonl(run_dir / "actions.jsonl")
    log = read_jsonl(run_dir / "trainer_log.jsonl")
    invalid = tail_mean(actions, "invalid")
    zero_var = tail_mean(actions, "zero_variance_groups")
    sps = seconds_per_step(log)
    hours = sps * planned_steps / 3600 if sps else None
    mem = max((x["peak_mem_gb"] for x in log if "peak_mem_gb" in x), default=None)
    checks = {
        "format": (invalid is not None and invalid < INVALID_MAX, f"invalid {invalid}"),
        "signal": (zero_var is not None and zero_var <= ZERO_VAR_MAX, f"zero-var {zero_var}"),
        "fp16": (bool(run.get("fp16_logits_finite")), f"finite {run.get('fp16_logits_finite')}"),
        "config": (not run.get("dropped_config_keys"), f"dropped {run.get('dropped_config_keys')}"),
    }
    if arm == "think":
        logged = any(x.get("mean_completion_tokens") is not None for x in actions)
        tokens = tail_mean(actions, "mean_completion_tokens")
        checks["lengths"] = (logged, f"mean completion tokens {tokens}")
        within = hours is not None and hours <= THINK_BUDGET_H
        checks["budget"] = (within, f"{hours and round(hours, 2)} h for {planned_steps} steps")
    else:
        checks["budget"] = (hours is not None, f"{hours and round(hours, 2)} h for {planned_steps}")
    return {
        "run": run_dir.name,
        "arm": arm,
        "checks": {k: {"pass": bool(ok), "value": v} for k, (ok, v) in checks.items()},
        "seconds_per_step": sps and round(sps, 2),
        "peak_mem_gb": mem,
        "all_pass": all(ok for ok, _ in checks.values()),
    }


def smoke_advice(result: dict) -> list[str]:
    c = result["checks"]
    out = []
    if not c["format"]["pass"]:
        out.append("Format rule fires: fix the encoding, or one format-only warm start per arm.")
    if not c["signal"]["pass"]:
        out.append("No-signal rule: raise sampling diversity once (e.g. temperature 1.2).")
    if not c["fp16"]["pass"]:
        out.append("FP16 overflow: stop, do not train; see DESIGN §6 for the fallback order.")
    if not c["config"]["pass"]:
        out.append("A GRPO setting was dropped: check it is harmless before the real runs.")
    if result["arm"] == "think" and not c["budget"]["pass"]:
        out.append("Think arm over budget: redo the warm start on Qwen2.5-0.5B-Instruct.")
    if result["arm"] == "think" and not c.get("lengths", {"pass": True})["pass"]:
        out.append("No completion lengths: TRL is not passing token ids; truncation is blind.")
    return out


# --- null rule ------------------------------------------------------------------------------------


def checkpoints(names: list[str], tag: str = "") -> dict[tuple[str, str], dict[int, str]]:
    """(arm, reward) -> {step: result name} for one model tag. Final adapters are not
    checkpoints here and are not used for the null rule."""
    from trustrl.hypotheses import parse_name

    out: dict[tuple[str, str], dict[int, str]] = {}
    for n in names:
        p = parse_name(n)
        if p and p["step"] is not None and p["tag"] == tag:
            out.setdefault((p["arm"], p["reward"]), {})[p["step"]] = n
    return out


def nearest(steps: list[int], target: int = NULL_STEP) -> int | None:
    return min(steps, key=lambda s: (abs(s - target), s)) if steps else None


def null_rule(rows: dict[str, dict], episodes, prompt_for_arm: dict[str, str]) -> list[dict]:
    from trustrl.report import paired_bootstrap, utilities

    ck = checkpoints(list(rows))
    out = []
    for arm in ("think", "token"):
        correct, shuffled = ck.get((arm, "correct"), {}), ck.get((arm, "shuffled"), {})
        step = nearest(sorted(set(correct) & set(shuffled)))
        prompt = prompt_for_arm.get(arm)
        if step is None or prompt not in rows:
            out.append({"arm": arm, "status": "not evaluable yet"})
            continue
        uc = utilities(rows[correct[step]], episodes)
        vs_prompt = paired_bootstrap(uc, utilities(rows[prompt], episodes), episodes)
        vs_shuf = paired_bootstrap(uc, utilities(rows[shuffled[step]], episodes), episodes)
        fires = vs_prompt["diff"] < NULL_MARGIN or vs_shuf["diff"] < NULL_MARGIN
        out.append(
            {
                "arm": arm,
                "step": step,
                "vs_prompt": vs_prompt,
                "vs_shuffled": vs_shuf,
                "status": "NULL: finish the matched controls, add nothing" if fires else "go on",
            }
        )
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Stop rules from the design, as numbers.")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("smoke")
    s.add_argument("runs", nargs="+", type=Path)
    s.add_argument("--planned-steps", type=int, default=200)
    n = sub.add_parser("null")
    n.add_argument("--split", default="val")
    n.add_argument("--eval", type=Path, default=Path("outputs/eval"))
    n.add_argument("--prompt-token", default="prompt-token-strong")
    n.add_argument("--prompt-think", default="warmstart")
    a = p.parse_args()

    if a.cmd == "smoke":
        for r in a.runs:
            res = smoke_checks(r, a.planned_steps)
            print(f"\n{res['run']} ({res['arm']}): {'PASS' if res['all_pass'] else 'CHECK'}")
            for k, v in res["checks"].items():
                print(f"  {'ok ' if v['pass'] else 'NO '} {k:8s} {v['value']}")
            print(f"  s/step {res['seconds_per_step']} · peak memory {res['peak_mem_gb']} GB")
            for line in smoke_advice(res):
                print("  -> " + line)
        return

    from trustrl.data import load_built
    from trustrl.report import load_rows

    rows = load_rows(a.split, a.eval)
    prompts = {"token": a.prompt_token, "think": a.prompt_think}
    for r in null_rule(rows, load_built()[a.split], prompts):
        print(json.dumps(r))


if __name__ == "__main__":
    main()
