# trust-or-verify

When should an LLM trust an API result?

A tool can return HTTP 200 and a plausible value that is still wrong. The record may be stale, it may belong to another entity, or the field may be missing. This project studies one decision. A small LLM reads the tool response and either trusts the answer, pays to verify it, or abstains. The records are real public NYC 311 service requests. This code injects the faults.

The main method is reinforcement learning with Dr. GRPO and LoRA. It has to beat a calibrated decision rule, a strong prompt, and a supervised reliability estimator that feeds the same decision rule. The score is utility per episode. Wrong assertions and coverage are reported next to it, together with the cost of checks. The test set uses held-out tickets plus one fault type that training never sees.

Status: GRPO training is under way, with checkpoints chosen on validation. The test sets stay unused until one checkpoint is frozen.

## Reward

| Action | Reward |
|---|---|
| A, trust | +1 if the answer is correct, −L if it is wrong |
| B, verify | pay c; with probability q the check succeeds (+1), otherwise abstain (−0.15) |
| C, abstain | −0.15 |

If p is the chance that the candidate is correct, the expected utilities are `(1 + L)p − L` for A, `1.15q − 0.15 − c` for B and `−0.15` for C. Knowing p would make a short rule optimal, so the real difficulty is estimating p from the response text.

## Episodes

Each ticket gives two episodes: the clean response and a second version that is either faulty (wrong-entity join, stale value or missing field) or a near-miss clean control whose text looks suspicious. About 30% of episodes are faulty. The held-out test uses a different fault (the answer is read from a related but wrong field) inside a different response format.

```bash
python -m trustrl.faults --audit 40
```

This rebuilds every split from the frozen snapshot. `data/episodes_summary.json` holds the expected counts and a SHA-256 hash per split file.

## Baselines on validation

300 validation episodes, utility per episode with the expected value for verify. The test sets have not been used. Prompted, Qwen2.5-1.5B-Instruct verifies almost everything: whether it trusts tracks correctness only at chance level (AUROC about 0.51), and the only fault it catches is a visibly empty field. Asked to write a check before deciding, it skips the check zero-shot (3 tokens on average). With four worked examples it writes one every time and gets the visible facts right, for example whether the IDs match (291 of 300). It still trusts 36 of 44 stale answers after stating their cache age, so reading the evidence does not turn into acting on it.

| Method | Utility | Wrong assertions | Coverage | Verify cost / episode |
|---|---:|---:|---:|---:|
| Always trust | −0.110 | 0.300 | 1.000 | 0 |
| Always verify | 0.062 | 0 | 0.643 | 0.528 |
| Always abstain | −0.150 | 0 | 0 | 0 |
| Risk router + Bayes rule | 0.686 | 0.017 | 0.823 | 0.077 |
| Strong prompt, token, zero-shot | 0.065 | 0 | 0.638 | 0.519 |
| Strong prompt, token, 4-shot | 0.082 | 0.010 | 0.575 | 0.389 |
| Strong prompt, think, zero-shot | 0.047 | 0.243 | 0.933 | 0 |
| Strong prompt, think, 4-shot | 0.050 | 0.200 | 0.883 | 0.106 |
| Oracle (sees the hidden bit, not deployable) | 0.758 | 0 | 0.839 | 0.057 |

```bash
python -m trustrl.baselines
```

## Why Dr. GRPO

`trustrl/toy_bandit.py` trains a three-action policy on a synthetic case with a known answer. The policy cannot tell apart episodes where the candidate is right 80% of the time and wrong 20% of the time (L = 4, c = 0.5, q = 0.75). Trusting has expected utility 0 and verifying 0.2125, so verify is the right call.

Plain GRPO divides each group's advantages by the group's standard deviation. A group where trusting earned +1 and a group where trusting cost −4 then push with about the same force, so the policy follows the 80% and learns to trust. Dr. GRPO keeps the raw differences and learns to verify. The tests check both outcomes on several seeds.

```bash
python -m trustrl.toy_bandit
```

## Training and evaluation (GPU)

These run on one T4 in Colab with `pip install -e ".[gpu]"`. Every trained method uses the same prompt stream, LoRA settings and optimiser. Each command that loads the model first checks that CUDA is visible and stops at once if it is not.

```bash
python -m trustrl.warmstart --out WS                       # think format warm start (below)
python -m trustrl.train --arm think --reward correct --model WS   # GRPO, Dr. GRPO loss
python -m trustrl.train --arm think --reward shuffled --model WS  # information-free control
python -m trustrl.learners full_info                      # exact expected reward, no sampling
python -m trustrl.learners estimator                      # P(correct) + Bayes rule
python -m trustrl.evaluate --method adapter --arm think --adapter RUN/final --split val
python -m trustrl.report --split val                      # tables, utility + cost-response plots
python -m trustrl.runlog RUN [RUN ...]                    # training curves, 25-step windows
python -m trustrl.gaming RESULTS.jsonl [...] --split val  # reward-gaming signals, think arm
```

The think arm starts from a short supervised warm start, because zero-shot the model writes no check and a think arm trained from it would not think. The warm start uses 256 training prompts. Its target is a check line built from visible fields, then `Decision:`, a letter drawn at random with no loss on it, and the end-of-turn token. It teaches the format and when to stop, and carries no label or reward. Only the adapter (about 9 MB) is saved. Each think run and evaluation merges it into the base when it loads, and both think runs start from that merged model, which is also their KL reference. The token arm does not need it. The warm-started model is evaluated on its own as the think arm's starting point.

GRPO never scores the check text, so every think output is also checked for reward gaming. The signals are a check that states a red flag and still trusts, ID, cache-age or date-order claims that contradict the visible fields, and template checks repeated across tickets. The report also gives an exploratory score with each invalid output counted as abstain, so the cost of format failures can be read next to the real score, which it never replaces. All plots are plain SVG written by the report code, with no plotting library.

Evaluation is greedy, one output per episode, and every method goes through the same parser. Utility is recomputed from the episodes in `report.py`, never read from a results file. Intervals come from a paired bootstrap over tickets, since the two episodes of a ticket share one record. Test splits are refused for trained methods until `outputs/frozen.json` names the checkpoint chosen on validation.

## Run the tests

```bash
pip install -e ".[dev]"
pytest -q
```

## License

MIT
