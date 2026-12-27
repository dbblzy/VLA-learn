# SO-101 insert experiment results — 2026-12-27

These JSON files are small summaries copied from the server after the runs
completed. They do not contain model weights.

| File | Stage | Key final validation MAE |
|---|---|---:|
| `pi05_summary.json` | π0.5, 5,000 steps | `0.0813434103` |
| `openpie06_summary.json` | OpenPIE-0.6 behavior cloning, 3,000 steps | `1.0765425840` |
| `openpie06_recap_summary.json` | OpenPIE-0.6 + offline/bootstrap RECAP-style, 1,500 steps | `0.9656563459` |
| `openpie06_recap_value_summary.json` | Auxiliary remaining-time value model | RMSE `108.3968277` frames |

The OpenPIE validation runs used `--eval-limit 128`; π0.5 used all 1,431
validation starts. The MAE values should therefore be compared mainly within a
stage's training curve, not as a strict cross-model leaderboard.

The RECAP stage is explicitly offline/bootstrap: the data contains successful
demonstrations only, without online rollouts, failures, rewards, or human
interventions. The value model is a small MLP trained from remaining frames.
