# trust-or-verify

When should an LLM trust an API result?

A tool can return HTTP 200 and a plausible value that is still wrong. The record may be stale, it may belong to another entity, or the field may be missing. This project studies one decision. A small LLM reads the tool response and either trusts the answer, pays to verify it, or abstains. The records are real public NYC 311 service requests. This code injects the faults.

The main method is reinforcement learning with Dr. GRPO and LoRA. It has to beat a calibrated decision rule, a strong prompt, and a supervised reliability estimator that feeds the same decision rule. The score is utility per episode. Wrong assertions and coverage are reported next to it, together with the cost of checks. The test set uses held-out tickets plus one fault type that training never sees.

Status: finished. Checkpoints and prompts were fixed on validation and committed in `outputs/frozen.json`, then both test sets were run once (December 2026).

## Results

The IID test has 800 episodes from new tickets with the training fault types. The held-out test has 600 episodes, and its faulty ones use the fault that training never sees. Utility per episode, with 95% intervals from a paired bootstrap over tickets.

| Method | IID test | Held-out test |
|---|---:|---:|
| Always trust | −0.069 [−0.175, 0.034] | −0.065 [−0.180, 0.055] |
| Always verify | 0.124 [0.091, 0.157] | 0.135 [0.094, 0.176] |
| Best action per cost cell, no reading | 0.342 [0.301, 0.382] | 0.354 [0.309, 0.401] |
| Strong prompt, token, zero-shot | 0.117 [0.083, 0.151] | 0.135 [0.094, 0.175] |
| Strong prompt, token, 4-shot | 0.139 [0.099, 0.178] | 0.121 [0.087, 0.156] |
| Strong prompt, think, zero-shot | 0.020 [−0.082, 0.120] | −0.065 [−0.180, 0.055] |
| Strong prompt, think, 4-shot | 0.135 [0.048, 0.220] | 0.104 [−0.006, 0.213] |
| GRPO, token | 0.123 [0.091, 0.155] | 0.134 [0.094, 0.175] |
| GRPO, token, shuffled rewards | 0.117 [0.083, 0.151] | 0.134 [0.094, 0.175] |
| GRPO, think | 0.055 [−0.042, 0.147] | 0.016 [−0.095, 0.129] |
| GRPO, think, shuffled rewards | 0.011 [−0.088, 0.110] | −0.030 [−0.149, 0.088] |
| Full-information learner | 0.123 [0.091, 0.156] | 0.135 [0.094, 0.176] |
| Reliability estimator + Bayes rule | 0.627 [0.587, 0.665] | 0.550 [0.476, 0.616] |
| Risk router + Bayes rule | 0.642 [0.600, 0.682] | 0.299 [0.207, 0.392] |
| Oracle (not deployable) | 0.770 [0.746, 0.793] | 0.780 [0.754, 0.806] |

Every prompt prints the three cost numbers, so a table that picks the best action for each of the 18 cost combinations, fitted on training data, needs no reading at all. Every trained policy scores at least 0.21 below it. On the held-out test the router does not beat it (difference −0.055 [−0.148, 0.034]), while the estimator does (0.195 [0.122, 0.262]). This baseline was added after the test results were seen.

**GRPO did not learn the decision.** The token policy verifies 98 to 100% of episodes, like the prompt it started from, and beats that prompt by 0.006 [0.000, 0.018]. Its shuffled-reward control gives the prompt's answer on 1,399 of the 1,400 test episodes. In the think arm, training mostly repaired the output format, and invalid answers fell from 12% to 0.3% on validation. Against its shuffled control the think policy gains 0.044 [0.008, 0.082], almost all of it from abstaining more on missing and stale answers. It still trusts 78% of the stale ones and never verifies. Four worked examples in the prompt did better than 200 GRPO steps, by 0.080 [0.002, 0.161].

**No language-model policy learned the price of a check.** Shown the same episodes at c = 0.1 and c = 0.9, the trained policies verify at the same rate. The 4-shot prompts verify more when checking costs more. The router, which takes c from the episode, verifies 44% of episodes at c = 0.1 and 11% at c = 0.9.

**The router failed on drift because of how two features were defined.** On the IID test the reliability estimator and the risk router tie (difference −0.015 [−0.050, 0.022]). On the held-out test the router falls to 0.299 while the estimator keeps 0.550, a gap of 0.250 [0.145, 0.353]. In every training episode the candidate is read from the field the question asks about, so two pairs of router features agree on all training data. `requested_blank` fires on exactly the episodes where `candidate_not_in_field` fires, and the fit splits one penalty between them. Under drift only the second fires. The text features also ask whether the notes name the agency in the asked field. In a drift episode the notes often name that agency, which counts as support for a candidate taken from another field. Router v2 removes `requested_blank` and measures the text features against the candidate. It makes the same choice as the router on all 800 IID test episodes.

**Confirmation on fresh tickets.** Router v2 was designed after seeing the held-out results. Its predictions were committed in `docs/CONFIRM_PROTOCOL.md` before a new held-out split of 600 unused tickets was scored (`confirm_test`, 1,200 episodes). Router v2 beat the router by 0.378 [0.323, 0.435]. It trusted 1.7% of drift episodes against 54% for the router, and it scored 0.682 against 0.333 for the costs-only table and 0.756 for the oracle. The frozen estimator scored 0.473 [0.414, 0.529] on the same split, between the two routers as predicted. That is 0.169 [0.094, 0.243] above the router and 0.209 [0.162, 0.257] below router v2, and it trusted 27.5% of drift episodes.

**What each method reads.** A second protocol (`docs/CUE_PROTOCOL.md`) built twin episodes from 353 fresh agency questions (`cue_test`). The twins move the candidate's agency between the assigned and intake fields, blank the notes, or remove that agency from the response. With the notes blank, all three methods raise p when the candidate sits in the asked field. The estimator raises it by 0.509 [0.491, 0.526], the router by 0.559 and router v2 by 0.706. With the notes kept, the routers follow the notes whenever notes and fields disagree. Router v2 gives p = 0.82 to a candidate taken from the intake field when the notes happen to name it. Both routers give 0.16 to a correct candidate when the notes name the other agency. The estimator lands in between in those two cells (0.51 and 0.26). It also lowers p by 0.17 when the candidate's agency appears nowhere in the response, which neither router measures. Router v2 wins on `confirm_test` because in this drift the notes usually name the assigned agency (158 of 183 sources). Its fix depends on that pattern, while the estimator weighs the fields and the notes together.

**Where the estimator's field reading comes from.** Training responses have a single `agency` field, and the agency question shares the word "assigned" with the held-out field name. A third protocol (`docs/FIELD_NAMES_PROTOCOL.md`) re-rendered the twins with other field names, each in both orders. Placement effect with blank notes:

| Field names | Asked field first | Asked field second |
|---|---:|---:|
| `assigned`, `intake` | 0.509 | 0.273 |
| `responsible`, `received_by` | 0.391 [0.374, 0.407] | 0.319 |
| `field_a`, `field_b` plus a legend | 0.377 | −0.260 |

The synonyms keep 77% of the original effect. The shared word adds little. With neutral names the estimator takes the first printed field as the asked one and ignores the legend, so the prediction that the effect survives reversal failed for that version. The estimator's robustness to this drift comes mostly from what the field names mean, which it brings from pretraining.

A null rule was fixed before any checkpoint was evaluated. At the checkpoint nearest step 120, training with correct rewards had to beat both the starting prompt and the shuffled control by 0.05 on validation, and it failed in both arms. These results are therefore reported as a null for GRPO at this scale. Supervised reliability estimation with an explicit decision rule did far better on both test sets.

```bash
make report        # tables, intervals and plots from the committed outputs/eval files
```

## Limits

- One seed, one model size (Qwen2.5-1.5B-Instruct), LoRA rank 8, learning rate 1e-5 and 200 steps. More steps, a higher learning rate or a larger model would be a new experiment.
- The faults are injected into real records by code. The results cover these fault types, not failures observed from production APIs.
- Verification is scored by its expected value and never executed.
- Training ran on free T4 GPUs. Two think runs were stopped by a usage limit and resumed from a saved checkpoint, and the token shuffled run and all evaluations ran on Kaggle instead of Colab. Token shuffled checkpoints scored on Kaggle gave exactly the answers of the same starting prompt scored on Colab, on all 300 validation episodes.
- The think warm start was lost once and rebuilt with the same settings. The rebuilt copy matched the original on more than 95% of validation decisions.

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

300 validation episodes, utility per episode with the expected value for verify. Prompted, Qwen2.5-1.5B-Instruct verifies almost everything: whether it trusts tracks correctness only at chance level (AUROC about 0.51), and the only fault it catches is a visibly empty field. Asked to write a check before deciding, it skips the check zero-shot (3 tokens on average). With four worked examples it writes one every time and gets the visible facts right, for example whether the IDs match (291 of 300). It still trusts 36 of 44 stale answers after stating their cache age, so reading the evidence does not turn into acting on it.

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
