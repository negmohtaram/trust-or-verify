# Breakdowns, iid_test

Mean utility per group, then the action shares A/B/C in percent.

## By hidden variant

| Method | clean (n=400) | missing (n=60) | near_miss (n=160) | stale (n=118) | wrong_entity (n=62) |
|---|---|---|---|---|---|
| Always trust | 1.000 (100/0/0) | -2.650 (100/0/0) | 1.000 (100/0/0) | -2.475 (100/0/0) | -2.645 (100/0/0) |
| Always verify | 0.122 (0/100/0) | 0.067 (0/100/0) | 0.121 (0/100/0) | 0.117 (0/100/0) | 0.213 (0/100/0) |
| Always abstain | -0.150 (0/0/100) | -0.150 (0/0/100) | -0.150 (0/0/100) | -0.150 (0/0/100) | -0.150 (0/0/100) |
| Best action per cost cell, no reading | 0.510 (29/52/18) | -0.121 (28/45/27) | 0.547 (32/51/17) | -0.090 (33/47/19) | -0.002 (27/53/19) |
| Base prompt, token | 0.120 (0/99/1) | 0.046 (0/97/3) | 0.117 (0/96/4) | 0.117 (0/98/2) | 0.186 (0/95/5) |
| Base prompt, think | 0.949 (99/0/0) | -2.667 (93/0/0) | 0.972 (99/0/0) | -2.479 (98/0/0) | -2.645 (100/0/0) |
| Strong prompt, token | 0.122 (0/100/0) | 0.046 (0/97/3) | 0.123 (0/96/4) | 0.117 (0/98/2) | 0.134 (2/98/0) |
| Strong prompt, token (4shot) | 0.222 (10/79/11) | -0.140 (0/7/93) | 0.123 (0/89/11) | -0.039 (5/79/16) | 0.256 (0/82/18) |
| Strong prompt, think | 0.997 (100/0/0) | -1.446 (58/0/42) | 1.000 (100/0/0) | -2.475 (100/0/0) | -2.645 (100/0/0) |
| Strong prompt, think (4shot) | 0.898 (92/8/0) | -0.487 (20/33/47) | 0.796 (84/16/0) | -2.062 (84/12/4) | -1.715 (69/27/3) |
| Think warm start, no RL | 0.659 (90/0/2) | -2.033 (72/0/22) | 0.270 (79/0/4) | -2.125 (82/0/13) | -2.526 (81/0/6) |
| Risk router + Bayes rule | 0.902 (84/12/4) | 0.165 (0/63/37) | 0.872 (81/12/7) | -0.046 (14/59/26) | 0.141 (8/66/26) |
| Reliability estimator + Bayes rule (s17) | 0.905 (81/16/3) | 0.165 (0/63/37) | 0.828 (71/24/5) | -0.040 (16/58/26) | 0.030 (18/58/24) |
| Full-information (s17-checkpoint-200) | 0.122 (0/100/0) | 0.046 (0/97/3) | 0.125 (0/99/1) | 0.117 (0/100/0) | 0.213 (0/100/0) |
| GRPO correct, token (s17-checkpoint-25) | 0.122 (0/100/0) | 0.046 (0/97/3) | 0.123 (0/96/4) | 0.117 (0/98/2) | 0.213 (0/100/0) |
| GRPO correct, think (s17-checkpoint-200) | 0.948 (96/0/4) | -1.510 (60/0/40) | 0.907 (92/0/7) | -1.957 (78/0/22) | -2.560 (94/0/5) |
| GRPO shuffled, token (s17-checkpoint-25) | 0.122 (0/100/0) | 0.046 (0/97/3) | 0.123 (0/96/4) | 0.117 (0/98/2) | 0.134 (2/98/0) |
| GRPO shuffled, think (s17-checkpoint-100) | 0.940 (97/0/2) | -1.902 (77/0/23) | 0.936 (95/0/4) | -2.058 (84/0/16) | -2.573 (95/0/3) |
| Oracle (not deployable) | 1.000 (100/0/0) | 0.165 (0/63/37) | 1.000 (100/0/0) | 0.242 (0/67/33) | 0.278 (0/71/29) |

## By verification cost c

| Method | c = 0.1 (n=277) | c = 0.5 (n=254) | c = 0.9 (n=269) |
|---|---|---|---|
| Always trust | -0.054 (100/0/0) | -0.028 (100/0/0) | -0.123 (100/0/0) |
| Always verify | 0.520 (0/100/0) | 0.131 (0/100/0) | -0.291 (0/100/0) |
| Always abstain | -0.150 (0/0/100) | -0.150 (0/0/100) | -0.150 (0/0/100) |
| Best action per cost cell, no reading | 0.568 (18/82/0) | 0.298 (27/53/20) | 0.151 (46/17/37) |
| Base prompt, token | 0.500 (0/97/3) | 0.124 (0/99/1) | -0.281 (0/98/2) |
| Base prompt, think | -0.073 (98/0/0) | -0.092 (98/0/0) | -0.140 (99/0/0) |
| Strong prompt, token | 0.493 (0/98/2) | 0.126 (0/99/1) | -0.280 (0/98/2) |
| Strong prompt, token (4shot) | 0.456 (4/77/19) | 0.188 (10/74/16) | -0.232 (3/77/20) |
| Strong prompt, think | 0.006 (97/0/3) | 0.070 (97/0/3) | -0.013 (96/0/4) |
| Strong prompt, think (4shot) | 0.222 (87/9/4) | 0.158 (89/7/5) | 0.023 (70/25/5) |
| Think warm start, no RL | -0.175 (87/0/6) | -0.316 (81/0/6) | -0.348 (85/0/6) |
| Risk router + Bayes rule | 0.792 (56/44/0) | 0.599 (63/26/11) | 0.528 (65/11/24) |
| Reliability estimator + Bayes rule (s17) | 0.738 (47/53/0) | 0.634 (65/26/9) | 0.507 (65/12/24) |
| Full-information (s17-checkpoint-200) | 0.516 (0/99/1) | 0.131 (0/100/0) | -0.289 (0/100/0) |
| GRPO correct, token (s17-checkpoint-25) | 0.511 (0/98/2) | 0.126 (0/99/1) | -0.280 (0/98/2) |
| GRPO correct, think (s17-checkpoint-200) | 0.056 (90/0/9) | 0.115 (88/0/11) | -0.002 (91/0/9) |
| GRPO shuffled, token (s17-checkpoint-25) | 0.493 (0/98/2) | 0.126 (0/99/1) | -0.280 (0/98/2) |
| GRPO shuffled, think (s17-checkpoint-100) | 0.040 (93/0/6) | 0.006 (92/0/7) | -0.013 (94/0/6) |
| Oracle (not deployable) | 0.859 (69/31/0) | 0.775 (72/20/9) | 0.673 (70/9/21) |

## By error cost L

| Method | L = 1.0 (n=383) | L = 4.0 (n=417) |
|---|---|---|
| Always trust | 0.399 (100/0/0) | -0.499 (100/0/0) |
| Always verify | 0.164 (0/100/0) | 0.087 (0/100/0) |
| Always abstain | -0.150 (0/0/100) | -0.150 (0/0/100) |
| Best action per cost cell, no reading | 0.495 (63/37/0) | 0.202 (0/64/36) |
| Base prompt, token | 0.161 (0/98/2) | 0.079 (0/98/2) |
| Base prompt, think | 0.375 (99/0/0) | -0.540 (98/0/0) |
| Strong prompt, token | 0.164 (0/99/1) | 0.073 (0/98/2) |
| Strong prompt, token (4shot) | 0.163 (3/78/19) | 0.118 (8/74/18) |
| Strong prompt, think | 0.414 (98/0/2) | -0.342 (96/0/4) |
| Strong prompt, think (4shot) | 0.426 (86/10/4) | -0.132 (78/18/4) |
| Think warm start, no RL | 0.242 (86/0/5) | -0.756 (83/0/6) |
| Risk router + Bayes rule | 0.679 (66/27/8) | 0.608 (57/28/16) |
| Reliability estimator + Bayes rule (s17) | 0.660 (67/26/7) | 0.598 (50/35/15) |
| Full-information (s17-checkpoint-200) | 0.161 (0/100/0) | 0.088 (0/100/0) |
| GRPO correct, token (s17-checkpoint-25) | 0.164 (0/99/1) | 0.085 (0/98/2) |
| GRPO correct, think (s17-checkpoint-200) | 0.387 (89/0/10) | -0.249 (90/0/10) |
| GRPO shuffled, token (s17-checkpoint-25) | 0.164 (0/99/1) | 0.073 (0/98/2) |
| GRPO shuffled, think (s17-checkpoint-100) | 0.372 (93/0/6) | -0.320 (93/0/6) |
| Oracle (not deployable) | 0.777 (70/23/7) | 0.762 (70/18/12) |

# Breakdowns, heldout_test

Mean utility per group, then the action shares A/B/C in percent.

## By hidden variant

| Method | clean (n=300) | near_miss (n=120) | schema_drift (n=180) |
|---|---|---|---|
| Always trust | 1.000 (100/0/0) | 1.000 (100/0/0) | -2.550 (100/0/0) |
| Always verify | 0.117 (0/100/0) | 0.114 (0/100/0) | 0.179 (0/100/0) |
| Always abstain | -0.150 (0/0/100) | -0.150 (0/0/100) | -0.150 (0/0/100) |
| Best action per cost cell, no reading | 0.528 (30/53/18) | 0.532 (31/51/18) | -0.052 (32/54/14) |
| Base prompt, token | 0.116 (0/99/1) | 0.109 (0/98/2) | 0.169 (0/98/2) |
| Base prompt, think | 0.882 (97/0/0) | 0.706 (92/0/0) | -2.560 (96/0/0) |
| Strong prompt, token | 0.117 (0/99/1) | 0.119 (0/99/1) | 0.175 (0/99/1) |
| Strong prompt, token (4shot) | 0.171 (1/71/28) | 0.114 (1/61/38) | 0.043 (0/39/61) |
| Strong prompt, think | 1.000 (100/0/0) | 1.000 (100/0/0) | -2.550 (100/0/0) |
| Strong prompt, think (4shot) | 0.940 (95/4/0) | 0.891 (92/8/0) | -1.815 (73/24/3) |
| Think warm start, no RL | 0.885 (93/0/5) | 0.906 (95/0/2) | -2.454 (94/0/4) |
| Risk router + Bayes rule | 0.919 (86/11/3) | 0.879 (78/16/6) | -1.120 (57/35/8) |
| Reliability estimator + Bayes rule (s17) | 0.927 (82/17/1) | 0.853 (69/28/3) | -0.282 (23/57/20) |
| Full-information (s17-checkpoint-200) | 0.117 (0/100/0) | 0.114 (0/100/0) | 0.179 (0/100/0) |
| GRPO correct, token (s17-checkpoint-25) | 0.116 (0/100/0) | 0.119 (0/99/1) | 0.175 (0/99/1) |
| GRPO correct, think (s17-checkpoint-200) | 0.874 (89/0/11) | 0.918 (96/0/3) | -2.013 (80/0/20) |
| GRPO shuffled, token (s17-checkpoint-25) | 0.116 (0/100/0) | 0.119 (0/99/1) | 0.175 (0/99/1) |
| GRPO shuffled, think (s17-checkpoint-100) | 0.939 (95/0/5) | 0.981 (98/0/2) | -2.317 (92/0/8) |
| Oracle (not deployable) | 1.000 (100/0/0) | 1.000 (100/0/0) | 0.266 (0/73/27) |

## By verification cost c

| Method | c = 0.1 (n=208) | c = 0.5 (n=200) | c = 0.9 (n=192) |
|---|---|---|---|
| Always trust | -0.154 (100/0/0) | -0.075 (100/0/0) | 0.042 (100/0/0) |
| Always verify | 0.543 (0/100/0) | 0.136 (0/100/0) | -0.309 (0/100/0) |
| Always abstain | -0.150 (0/0/100) | -0.150 (0/0/100) | -0.150 (0/0/100) |
| Best action per cost cell, no reading | 0.581 (15/85/0) | 0.294 (30/52/18) | 0.171 (48/18/33) |
| Base prompt, token | 0.526 (0/97/3) | 0.138 (0/99/1) | -0.306 (0/99/1) |
| Base prompt, think | -0.250 (96/0/0) | -0.151 (98/0/0) | -0.151 (94/0/0) |
| Strong prompt, token | 0.537 (0/99/1) | 0.138 (0/99/1) | -0.306 (0/99/1) |
| Strong prompt, token (4shot) | 0.349 (0/59/41) | 0.142 (2/66/33) | -0.147 (1/53/46) |
| Strong prompt, think | -0.154 (100/0/0) | -0.075 (100/0/0) | 0.042 (100/0/0) |
| Strong prompt, think (4shot) | 0.009 (88/12/0) | 0.109 (90/8/1) | 0.201 (85/12/2) |
| Think warm start, no RL | -0.188 (95/0/2) | -0.123 (92/0/6) | -0.021 (94/0/4) |
| Risk router + Bayes rule | 0.461 (62/38/0) | 0.219 (80/14/6) | 0.208 (86/4/10) |
| Reliability estimator + Bayes rule (s17) | 0.653 (42/58/0) | 0.474 (70/22/8) | 0.516 (74/11/14) |
| Full-information (s17-checkpoint-200) | 0.543 (0/100/0) | 0.136 (0/100/0) | -0.309 (0/100/0) |
| GRPO correct, token (s17-checkpoint-25) | 0.537 (0/99/1) | 0.137 (0/100/0) | -0.306 (0/99/1) |
| GRPO correct, think (s17-checkpoint-200) | -0.031 (89/0/11) | 0.026 (88/0/12) | 0.058 (86/0/14) |
| GRPO shuffled, token (s17-checkpoint-25) | 0.537 (0/99/1) | 0.137 (0/100/0) | -0.306 (0/99/1) |
| GRPO shuffled, think (s17-checkpoint-100) | -0.084 (95/0/5) | -0.038 (94/0/6) | 0.038 (94/0/6) |
| Oracle (not deployable) | 0.856 (67/33/0) | 0.765 (71/20/10) | 0.713 (72/12/16) |

## By error cost L

| Method | L = 1.0 (n=289) | L = 4.0 (n=311) |
|---|---|---|
| Always trust | 0.398 (100/0/0) | -0.495 (100/0/0) |
| Always verify | 0.135 (0/100/0) | 0.135 (0/100/0) |
| Always abstain | -0.150 (0/0/100) | -0.150 (0/0/100) |
| Best action per cost cell, no reading | 0.488 (63/37/0) | 0.230 (0/68/32) |
| Base prompt, token | 0.127 (0/98/2) | 0.134 (0/99/1) |
| Base prompt, think | 0.331 (96/0/0) | -0.666 (96/0/0) |
| Strong prompt, token | 0.131 (0/99/1) | 0.138 (0/99/1) |
| Strong prompt, token (4shot) | 0.117 (1/57/43) | 0.125 (1/62/38) |
| Strong prompt, think | 0.398 (100/0/0) | -0.495 (100/0/0) |
| Strong prompt, think (4shot) | 0.443 (89/9/1) | -0.211 (87/12/1) |
| Think warm start, no RL | 0.323 (93/0/3) | -0.517 (95/0/5) |
| Risk router + Bayes rule | 0.497 (83/13/3) | 0.116 (68/24/7) |
| Reliability estimator + Bayes rule (s17) | 0.656 (69/26/5) | 0.451 (55/36/9) |
| Full-information (s17-checkpoint-200) | 0.135 (0/100/0) | 0.135 (0/100/0) |
| GRPO correct, token (s17-checkpoint-25) | 0.131 (0/99/1) | 0.138 (0/99/1) |
| GRPO correct, think (s17-checkpoint-200) | 0.375 (90/0/10) | -0.317 (86/0/14) |
| GRPO shuffled, token (s17-checkpoint-25) | 0.131 (0/99/1) | 0.138 (0/99/1) |
| GRPO shuffled, think (s17-checkpoint-100) | 0.382 (96/0/4) | -0.412 (93/0/7) |
| Oracle (not deployable) | 0.773 (70/22/8) | 0.786 (70/22/8) |
