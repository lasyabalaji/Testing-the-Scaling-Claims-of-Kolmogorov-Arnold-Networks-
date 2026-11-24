| mode | phase | what it does | wall-clock | ok | note |
|---|---|---|---|---|---|
| `--full` | 0 | setup / feasibility | 31s | yes |  |
| `--full` | 1 | KAN from scratch + hand-checks | 56.2 min | yes | parts run separately: hand-check 2 2369 s + ablation 350 s (2026-11-01) + hand-check 1 654 s (sum of its 6 measured training times, 2026-10-30); spline/unit tests take seconds |
| `--full` | 2 | scaling reproduction | 5.9 h | yes | two sittings after a memory stop: 4819 s for the first 17 runs + 16461.9 s for the other 383 |
| `--full` | 3 | matched comparison + Adam stress | 2.1 h | yes |  |
| `--full` | 4 | catastrophic forgetting | 27.2 min | yes | 1548.6 s for 35 runs + 82.2 s for the 5 'scales frozen' diagnostic runs |
| `--quick` | 0 | setup / feasibility | 27s | yes |  |
| `--quick` | 1 | KAN from scratch + hand-checks | 86s | yes |  |
| `--quick` | 2 | scaling reproduction | 2.3 min | yes |  |
| `--quick` | 3 | matched comparison + Adam stress | 1.5 min | yes |  |
| `--quick` | 4 | catastrophic forgetting | 28s | yes |  |
| `--quick` | all | total | 6.2 min (0.1 h) | | |
| `--full` | all | total | 562.5 min (9.4 h) | | |
