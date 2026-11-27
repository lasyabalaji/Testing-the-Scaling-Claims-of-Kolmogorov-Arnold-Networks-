| mode | phase | what it does | wall-clock | ok | note |
|---|---|---|---|---|---|
| `--full` | 0 | setup / feasibility | 31s | yes |  |
| `--full` | 1 | KAN from scratch + hand-checks | 56.2 min | yes | parts run separately: hand-check 2 2369 s + ablation 350 s (2026-11-01) + hand-check 1 654 s (sum of its 6 measured training times, 2026-10-30); spline/unit tests take seconds |
| `--full` | 2 | scaling reproduction | 2.1 h | yes | resumed run on 2026-11-26: only the 8 remaining four_var boundary-fix KAN runs (~2.1 h). A from-scratch phase 2 takes ~6 h (5.9 h measured on 2026-11-01, before the boundary fix). |
| `--full` | 3 | matched comparison + Adam stress | 4.4 h | yes | resumed run on 2026-11-26: the 280 Adam runs (3 lrs, ~4.4 h). A from-scratch phase 3 (420 runs) takes ~5.5 h: 2.1 h measured on 2026-11-01 for 200 runs, minus ~1.1 h of Adam KAN runs that were redone, plus 4.4 h. |
| `--full` | 4 | catastrophic forgetting | 27.2 min | yes | 1548.6 s for 35 runs + 82.2 s for the 5 'scales frozen' diagnostic runs |
| `--full` | 6 | official pykan failure-rate check | 58.4 min | yes |  |
| `--full` | 7 | pykan with a uniform grid (product) | 25.3 min | yes |  |
| `--quick` | 0 | setup / feasibility | 27s | yes |  |
| `--quick` | 1 | KAN from scratch + hand-checks | 86s | yes |  |
| `--quick` | 2 | scaling reproduction | 2.3 min | yes |  |
| `--quick` | 3 | matched comparison + Adam stress | 1.5 min | yes |  |
| `--quick` | 4 | catastrophic forgetting | 28s | yes |  |
| `--quick` | all | total | 6.2 min (0.1 h) | | |
| `--full` | all | total | 555.7 min (9.3 h) | | |
