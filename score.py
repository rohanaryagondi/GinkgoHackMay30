#!/usr/bin/env python3
"""Score a holdout submission the way the VCPI contest judges score the real test.

What it does
------------
1. Loads the committed scaffold-holdout artifacts:
     holdout_truth.parquet    (compound, gene_id, expression)        — real truth
     holdout_weights.parquet  (gene_id, compound, weight)            — real Mejia weights
     holdout_active.csv       (compound, active)                     — active subset flags
2. Loads a submission parquet (long: compound, gene_id, predicted_expression).
3. Restricts to the ACTIVE compounds (the only ones the leaderboard scores).
4. Computes the mean per-compound Mejia-weighted MSE with the OFFICIAL scorer
   (`score_compounds` / `aggregate_leaderboards`, vendored verbatim).
5. Prints the result and writes last_score.json.

Usage
-----
    python score.py                          # scores the newest submissions/*.parquet
    python score.py submissions/my_run.parquet

This is a faithful LOCAL PROXY for the hidden test leaderboard: same metric,
same real Mejia weights, same active-only aggregation — but on a fixed set of
TRAINING compounds held out by Bemis-Murcko scaffold (so the truth is known).
Use it to compare models before you spend a real submission. The absolute number
runs a little higher than the global scaffold-CV figure because this holdout
sample is slightly harder than average; what matters is the RELATIVE ranking.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Make the vendored official scorer importable.
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "vendor"))
from vcpi_prediction_contest import score_compounds, aggregate_leaderboards  # noqa: E402

TRUTH_PATH = ROOT / "holdout_truth.parquet"
WEIGHTS_PATH = ROOT / "holdout_weights.parquet"
ACTIVE_PATH = ROOT / "holdout_active.csv"
SUBMISSIONS_DIR = ROOT / "submissions"
OUT_JSON = ROOT / "last_score.json"

# Reference anchors (see README). Lower wMSE is better.
MEAN_BASELINE = 0.5352   # contest global mean-baseline anchor
BEST = 0.4680            # our best global scaffold-CV ensemble (champion config)

COMPOUND, GENE, EXPR, PRED = "compound", "gene_id", "expression", "predicted_expression"


def _pick_submission() -> Path:
    if len(sys.argv) > 1:
        p = Path(sys.argv[1])
        if not p.is_absolute():
            p = ROOT / p
        if not p.exists():
            sys.exit(f"ERROR: submission not found: {p}")
        return p
    cands = sorted(SUBMISSIONS_DIR.glob("*.parquet"), key=lambda x: x.stat().st_mtime)
    if not cands:
        sys.exit(f"ERROR: no *.parquet found in {SUBMISSIONS_DIR}")
    return cands[-1]


def main() -> None:
    sub_path = _pick_submission()
    print(f"Scoring submission: {sub_path.name}", flush=True)

    truth = pd.read_parquet(TRUTH_PATH)
    weights_long = pd.read_parquet(WEIGHTS_PATH)
    active = pd.read_csv(ACTIVE_PATH)
    pred = pd.read_parquet(sub_path)

    # ---- Normalise dtypes / column names ----
    for df in (truth, weights_long, active, pred):
        if COMPOUND in df.columns:
            df[COMPOUND] = df[COMPOUND].astype(str)
        if GENE in df.columns:
            df[GENE] = df[GENE].astype(str)

    missing_cols = {COMPOUND, GENE, PRED} - set(pred.columns)
    if missing_cols:
        sys.exit(f"ERROR: submission missing required columns: {sorted(missing_cols)}. "
                 f"Expected long format: {COMPOUND}, {GENE}, {PRED}.")

    # ---- Validate submission ----
    if pred[PRED].isna().any():
        sys.exit(f"ERROR: submission has {int(pred[PRED].isna().sum())} NaN predictions.")
    n_neg = int((pred[PRED] < 0).sum())
    if n_neg:
        sys.exit(f"ERROR: submission has {n_neg} negative predictions "
                 f"(predictions must be non-negative log2(CPM+1) values).")

    active_ids = set(active.loc[active["active"].astype(bool), COMPOUND])
    n_active_total = len(active_ids)

    # Active compounds present in the submission (the scored set).
    sub_ids = set(pred[COMPOUND].unique())
    scored_ids = sorted(active_ids & sub_ids)
    if not scored_ids:
        sys.exit("ERROR: submission covers none of the active holdout compounds. "
                 "Make sure your submission's `compound` values are the holdout "
                 "compound IDs (see holdout_active.csv).")
    missing_active = sorted(active_ids - sub_ids)
    if missing_active:
        print(f"WARNING: submission is missing {len(missing_active)} of "
              f"{n_active_total} active holdout compounds; scoring only the "
              f"{len(scored_ids)} present.", flush=True)

    genes = sorted(truth[GENE].unique())

    truth_s = truth[truth[COMPOUND].isin(scored_ids)]
    pred_s = pred[pred[COMPOUND].isin(scored_ids)]

    # Build the (n_genes x n_compounds) weight matrix the scorer expects.
    w_mat = (weights_long[weights_long[COMPOUND].isin(scored_ids)]
             .pivot(index=GENE, columns=COMPOUND, values="weight")
             .reindex(index=genes, columns=scored_ids))
    if w_mat.isna().any().any():
        sys.exit("ERROR: holdout weights are missing entries for some scored "
                 "(gene, compound) pairs — artifact build is inconsistent.")

    # ---- Official scorer ----
    per = score_compounds(truth_s, pred_s, gene_filter=genes, weights=w_mat)
    agg = aggregate_leaderboards(per)
    mean_wmse = float(agg["wmse_mean"])
    n_scored = int(agg["n_compounds"])

    vs_base = (mean_wmse - MEAN_BASELINE) / MEAN_BASELINE * 100.0
    vs_best = (mean_wmse - BEST) / BEST * 100.0

    print("\n" + "=" * 58)
    print("  VCPI scaffold-holdout score (official metric, real Mejia weights)")
    print("=" * 58)
    print(f"  mean wMSE (active subset) : {mean_wmse:.4f}")
    print(f"  active compounds scored   : {n_scored}/{n_active_total}")
    print(f"  vs mean baseline ({MEAN_BASELINE:.4f}) : {vs_base:+.1f}%  "
          f"({'better' if mean_wmse < MEAN_BASELINE else 'worse'})")
    print(f"  vs our best     ({BEST:.4f}) : {vs_best:+.1f}%  "
          f"({'better' if mean_wmse < BEST else 'worse'})")
    print("=" * 58 + "\n")

    result = {
        "submission": sub_path.name,
        "mean_wmse_active": round(mean_wmse, 6),
        "n_active_scored": n_scored,
        "n_active_total": n_active_total,
        "n_missing_active": len(missing_active),
        "mean_baseline_anchor": MEAN_BASELINE,
        "best_anchor": BEST,
        "vs_mean_baseline_pct": round(vs_base, 3),
        "vs_best_pct": round(vs_best, 3),
        "beats_mean_baseline": bool(mean_wmse < MEAN_BASELINE),
        "beats_best": bool(mean_wmse < BEST),
    }
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Wrote {OUT_JSON.name}")

    # GitHub Actions job summary (markdown), if running in CI.
    import os
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        verdict_b = "✅ beats" if result["beats_mean_baseline"] else "❌ worse than"
        verdict_best = "🏆 beats our best!" if result["beats_best"] else "below our best"
        with open(summary, "a") as fh:
            fh.write(f"## Holdout score — `{sub_path.name}`\n\n")
            fh.write("| metric | value |\n|---|---|\n")
            fh.write(f"| **mean wMSE (active)** | **{mean_wmse:.4f}** |\n")
            fh.write(f"| active compounds scored | {n_scored}/{n_active_total} |\n")
            fh.write(f"| vs mean baseline ({MEAN_BASELINE:.4f}) | {vs_base:+.1f}% ({verdict_b}) |\n")
            fh.write(f"| vs our best ({BEST:.4f}) | {vs_best:+.1f}% ({verdict_best}) |\n")
            if missing_active:
                fh.write(f"\n> ⚠️ Missing {len(missing_active)} active holdout compounds; "
                         f"scored only the {n_scored} present.\n")


if __name__ == "__main__":
    main()
