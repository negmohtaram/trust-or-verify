| Method | val utility [95% CI] | Wrong assertions % | Coverage % | Verify cost / episode |
|---|---|---|---|---|
| Always trust | -0.110 [-0.283, 0.063] | 30.0 | 100.0 | 0.000 |
| Always verify | 0.062 [0.001, 0.121] | 0.0 | 64.3 | 0.528 |
| Always abstain | -0.150 [-0.150, -0.150] | 0.0 | 0.0 | 0.000 |
| Base prompt, token | 0.065 [0.005, 0.123] | 0.0 | 64.1 | 0.522 |
| Base prompt, think | -0.150 [-0.322, 0.025] | 28.0 | 97.3 | 0.000 |
| Strong prompt, token | 0.065 [0.005, 0.123] | 0.0 | 63.8 | 0.519 |
| Strong prompt, token (4shot) | 0.082 [0.012, 0.149] | 1.0 | 57.5 | 0.389 |
| Strong prompt, think | 0.047 [-0.118, 0.207] | 24.3 | 93.3 | 0.000 |
| Strong prompt, think (4shot) | 0.050 [-0.104, 0.204] | 20.0 | 88.3 | 0.106 |
| Risk router + Bayes rule | 0.686 [0.635, 0.735] | 1.7 | 82.3 | 0.077 |
| Oracle (not deployable) | 0.758 [0.718, 0.798] | 0.0 | 83.9 | 0.057 |
