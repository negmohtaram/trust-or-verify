# Breakdowns, confirm_test

Mean utility per group, then the action shares A/B/C in percent.

## By hidden variant

| Method | clean (n=600) | near_miss (n=240) | schema_drift (n=360) |
|---|---|---|---|
| Always trust | 1.000 (100/0/0) | 1.000 (100/0/0) | -2.550 (100/0/0) |
| Always verify | 0.121 (0/100/0) | 0.141 (0/100/0) | 0.084 (0/100/0) |
| Always abstain | -0.150 (0/0/100) | -0.150 (0/0/100) | -0.150 (0/0/100) |
| Best action per cost cell, no reading | 0.533 (31/51/18) | 0.566 (33/52/14) | -0.155 (35/47/18) |
| Risk router + Bayes rule | 0.916 (86/12/2) | 0.864 (80/13/6) | -1.092 (54/34/12) |
| Risk router v2 + Bayes rule | 0.917 (86/12/2) | 0.861 (80/14/6) | 0.170 (2/64/34) |
| Reliability estimator + Bayes rule (s17) | 0.920 (81/18/1) | 0.881 (75/22/3) | -0.545 (28/48/24) |
| Oracle (not deployable) | 1.000 (100/0/0) | 1.000 (100/0/0) | 0.186 (0/64/36) |

## By verification cost c

| Method | c = 0.1 (n=408) | c = 0.5 (n=400) | c = 0.9 (n=392) |
|---|---|---|---|
| Always trust | -0.074 (100/0/0) | -0.020 (100/0/0) | -0.102 (100/0/0) |
| Always verify | 0.518 (0/100/0) | 0.095 (0/100/0) | -0.287 (0/100/0) |
| Always abstain | -0.150 (0/0/100) | -0.150 (0/0/100) | -0.150 (0/0/100) |
| Best action per cost cell, no reading | 0.574 (14/86/0) | 0.293 (34/47/19) | 0.124 (49/17/34) |
| Risk router + Bayes rule | 0.415 (70/30/0) | 0.353 (73/19/8) | 0.136 (83/6/10) |
| Risk router v2 + Bayes rule | 0.805 (57/43/0) | 0.650 (59/28/13) | 0.586 (62/12/26) |
| Reliability estimator + Bayes rule (s17) | 0.605 (49/51/0) | 0.469 (68/23/9) | 0.339 (74/8/18) |
| Oracle (not deployable) | 0.851 (71/29/0) | 0.759 (72/18/10) | 0.655 (68/10/22) |

## By error cost L

| Method | L = 1.0 (n=581) | L = 4.0 (n=619) |
|---|---|---|
| Always trust | 0.401 (100/0/0) | -0.502 (100/0/0) |
| Always verify | 0.112 (0/100/0) | 0.116 (0/100/0) |
| Always abstain | -0.150 (0/0/100) | -0.150 (0/0/100) |
| Best action per cost cell, no reading | 0.465 (67/33/0) | 0.210 (0/66/34) |
| Risk router + Bayes rule | 0.491 (81/15/4) | 0.127 (69/22/8) |
| Risk router v2 + Bayes rule | 0.697 (63/26/11) | 0.668 (56/30/14) |
| Reliability estimator + Bayes rule (s17) | 0.639 (69/23/8) | 0.317 (58/33/9) |
| Oracle (not deployable) | 0.754 (70/19/11) | 0.757 (70/20/11) |
