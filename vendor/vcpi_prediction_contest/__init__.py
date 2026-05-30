"""Vendored subset of the official VCPI contest scorer.

Only the scoring metric (``metrics.py``) is vendored — it is the exact code the
contest leaderboard server runs to compute the per-compound weighted MSE, and it
depends only on numpy + pandas. The full upstream package
(``vcpi_prediction_contest``, v0.1.0) also bundles data loaders and weight
computation, but those are not needed to score a submission against a known
truth + weights, and they pull heavier deps (requests, loguru). Vendoring keeps
the CI runner minimal and pip-only.

Source: vcpi_prediction_contest 0.1.0,
        virtualcell-vcpi/vcpi-prediction-contest-2026.

Exposed:
  score_compounds(truth_long, prediction_long, gene_filter=, weights=) -> per-compound wMSE
  aggregate_leaderboards(per_compound) -> {"n_compounds", "wmse_mean"}
  wmse, align_long_frames, compute_variance_weights, and the canonical column names.
"""

from vcpi_prediction_contest.metrics import (
    COMPOUND_COL,
    EXPRESSION_COL,
    GENE_COL,
    PRED_COL,
    aggregate_leaderboards,
    align_long_frames,
    compute_variance_weights,
    score_compounds,
    wmse,
)

__all__ = [
    "COMPOUND_COL",
    "EXPRESSION_COL",
    "GENE_COL",
    "PRED_COL",
    "aggregate_leaderboards",
    "align_long_frames",
    "compute_variance_weights",
    "score_compounds",
    "wmse",
]
