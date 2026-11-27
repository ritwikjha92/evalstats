"""evalstats: small, tested statistics for agent and LLM evaluation."""

from .metrics import (pass_at_k, pass_hat_k, per_task_rates, mean_pass_at_k, mean_pass_hat_k,
                      bootstrap_ci, paired_bootstrap, mcnemar_exact, difficulty_bands)

__all__ = ["pass_at_k", "pass_hat_k", "per_task_rates", "mean_pass_at_k", "mean_pass_hat_k",
           "bootstrap_ci", "paired_bootstrap", "mcnemar_exact", "difficulty_bands"]
__version__ = "0.1.0"
