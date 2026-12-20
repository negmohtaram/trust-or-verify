# trust-or-verify

When should an LLM trust an API result?

A tool can return HTTP 200 and a plausible value that is still wrong. The record may be stale, it may belong to another entity, or the field may be missing. This project studies one decision. A small LLM reads the tool response and either trusts the answer, pays to verify it, or abstains. The records are real public NYC 311 service requests. This code injects the faults.

The main method is reinforcement learning with Dr. GRPO and LoRA. It has to beat a calibrated decision rule, a strong prompt, and a supervised reliability estimator that feeds the same decision rule. The score is utility per episode. Wrong assertions and coverage are reported next to it, together with the cost of checks. The test set uses held-out tickets plus one fault type that training never sees.

Status: early work. The data snapshot, the fault injector, the reward, the environment and the output parsers are in place, with tests. No model has been trained yet.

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

## Run the tests

```bash
pip install -e ".[dev]"
pytest -q
```

## License

MIT
