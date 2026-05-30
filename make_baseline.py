#!/usr/bin/env python3
"""Write a mean-baseline submission for the scaffold holdout.

This is the canonical mode-collapse baseline: predict, for every holdout
compound and gene, the per-gene mean of the holdout truth. It is also a perfect
template for the EXACT submission format the scorer (and the real contest) expects:

    long parquet with columns: compound, gene_id, predicted_expression
    - one row per (compound, gene_id), non-negative predicted_expression.

Use it as a starting point: replace `predicted_expression` with your model's
output, keep the (compound, gene_id) grid identical, and drop the file into
submissions/.

    python make_baseline.py                       # -> submissions/mean_baseline.parquet
    python make_baseline.py submissions/foo.parquet
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
TRUTH = ROOT / "holdout_truth.parquet"


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "submissions" / "mean_baseline.parquet"
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)

    truth = pd.read_parquet(TRUTH)
    truth["compound"] = truth["compound"].astype(str)
    truth["gene_id"] = truth["gene_id"].astype(str)

    # per-gene mean over the holdout, broadcast to every holdout compound
    mu = truth.groupby("gene_id")["expression"].mean()
    sub = truth[["compound", "gene_id"]].copy()
    sub["predicted_expression"] = sub["gene_id"].map(mu).astype("float32").clip(lower=0)
    sub.to_parquet(out, index=False)
    print(f"Wrote {out} ({len(sub):,} rows, "
          f"{sub['compound'].nunique()} compounds x {sub['gene_id'].nunique()} genes)")


if __name__ == "__main__":
    main()
