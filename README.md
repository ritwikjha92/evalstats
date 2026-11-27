# evalstats

Small, dependency-free, tested statistics for evaluating **stochastic agents and LLMs**:
the numbers people quote (pass@k, pass^k) and the ones they usually skip (confidence
intervals, paired significance tests, difficulty bands).

```python
from evalstats import pass_at_k, pass_hat_k, bootstrap_ci, paired_bootstrap, mcnemar_exact

pass_at_k(n=5, c=2, k=2)    # 0.7  chance that at least one of 2 draws is correct
pass_hat_k(n=5, c=2, k=2)   # 0.1  chance that all 2 draws are correct (reliability)
```

## Why both pass@k and pass^k

`pass@k` rewards a lucky attempt. `pass^k` asks whether the agent succeeds *every* time, which is
what matters when a run cannot be retried. A model can look strong on the first and weak on the second.
Both are computed from `n` attempts per task with the unbiased combinatorial estimators, so they
work with any `n >= k`.

## Functions

| Function | Use |
| --- | --- |
| `pass_at_k`, `mean_pass_at_k` | best-of-k, per task and averaged over tasks |
| `pass_hat_k`, `mean_pass_hat_k` | all-k-succeed reliability |
| `bootstrap_ci` | percentile CI for the mean, resampling tasks |
| `paired_bootstrap` | model A vs model B on the same tasks: difference, 95% CI, p-value |
| `mcnemar_exact` | exact McNemar test on paired pass/fail outcomes |
| `wilson_interval` | CI for a single pass rate |
| `difficulty_bands` | split tasks into solved / frontier / unsolved by observed rate |

## CLI

```bash
pip install -e .
evalstats examples/synthetic_attempts.json -k 4
```

Input is `{"task-id": [true, false, ...]}`. `examples/synthetic_attempts.json` is **synthetic**
(12 tasks, 8 simulated attempts each) and exists only to show the output format; it is not model data.

## Notes

- Bootstrap resamples tasks, not attempts, so intervals reflect task sampling noise.
- With few tasks the intervals are wide. That is the honest answer, not a bug.
- `difficulty_bands` is a triage aid: tasks nobody solves are as likely to be broken as hard.

## Development

```bash
pip install -e ".[dev]" && pytest
```

MIT licensed.
