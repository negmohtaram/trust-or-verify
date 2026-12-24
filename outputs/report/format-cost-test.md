### Format cost on iid_test (exploratory: invalid outputs counted as abstain)

| Method | Invalid % | Utility | Invalid as abstain | Format cost [95% CI] |
|---|---:|---:|---:|---:|
| Base prompt, think | 1.6 | -0.102 | -0.054 | 0.048 [0.020, 0.080] |
| Think warm start, no RL | 9.6 | -0.278 | -0.007 | 0.271 [0.203, 0.345] |
| GRPO correct, think (s17-checkpoint-200) | 0.5 | 0.055 | 0.061 | 0.005 [0.001, 0.011] |
| GRPO shuffled, think (s17-checkpoint-100) | 0.7 | 0.011 | 0.027 | 0.016 [0.003, 0.034] |

### Format cost on heldout_test (exploratory: invalid outputs counted as abstain)

| Method | Invalid % | Utility | Invalid as abstain | Format cost [95% CI] |
|---|---:|---:|---:|---:|
| Base prompt, think | 4.2 | -0.185 | -0.080 | 0.106 [0.052, 0.169] |
| Think warm start, no RL | 2.0 | -0.113 | -0.076 | 0.037 [0.015, 0.066] |
| GRPO correct, think (s17-checkpoint-200) | 0.2 | 0.016 | 0.023 | 0.007 [0.000, 0.021] |
