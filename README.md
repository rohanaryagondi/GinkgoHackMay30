# GinkgoHackMay30 — VCPI Drug-seq holdout leaderboard

A local stand-in for the contest leaderboard. Push a predictions file, GitHub
Actions scores it **the exact way the judges will**, and you get the
Mejia-weighted MSE (wMSE) back in the Actions log and the job summary.

> **New here?** Read **[MODEL.md](MODEL.md)** — how our current model works and where we
> stand (best scaffold-CV wMSE **0.4680**, vs the 0.5352 mean baseline). The model code is
> in **[`model/`](model/)**.

The contest judges score against **hidden test-compound truth** that we do not
have. So this repo scores against a **scaffold holdout**: a fixed set of 180
**training** compounds (truth known) held out by Bemis-Murcko scaffold — scored
with the **official metric** and the **real published Mejia weights** on the
**active subset**. It is a faithful proxy you can iterate against without burning
a real submission.

---

## TL;DR — how to use it

1. Produce a predictions file for the **180 holdout compounds** (IDs in
   [`holdout_active.csv`](holdout_active.csv)) in the long format below.
2. Commit it to `submissions/`:
   ```bash
   cp my_model_holdout.parquet submissions/my_model.parquet
   git add submissions/my_model.parquet && git commit -m "score my_model" && git push
   ```
3. The **Score holdout submission** Action runs and reports the mean wMSE in the
   run's **Summary** tab and in the job log. Lower is better.

Score locally first (fast, no CI wait):
```bash
pip install -r requirements.txt
python score.py submissions/my_model.parquet
```

---

## The metric (what you're scored on)

- **wMSE(compound c) = Σ_gene w[g,c] · (pred − truth)²**, where `w[g,c]` are the
  published **Mejia per-(gene,compound) weights** (each compound's weights sum to
  1, concentrated on its *distinctive* genes). The leaderboard reports the
  **mean wMSE over the active compounds**. Lower is better; 0 is perfect.
- **Active subset**: compounds with a real perturbation signal (≥5 genes
  deviating ≥0.5 log2 units from the population mean). The judges score **only**
  active compounds, so this repo does too. All 180 holdout compounds are active.
- The scorer here is the **official** `vcpi_prediction_contest.metrics`
  (`score_compounds` + `aggregate_leaderboards`), vendored verbatim under
  [`vendor/`](vendor/vcpi_prediction_contest/) so CI needs only `numpy`,
  `pandas`, `pyarrow`.

## Anchors (on this 180-compound holdout)

| submission | mean wMSE (active) |
|---|---|
| mean baseline (predict per-gene mean) | **0.5441** |
| our champion ensemble (OOF on these compounds) | ~0.49 |

Reference points from the full project (global scaffold-CV, not this subsample):
mean baseline ≈ **0.5352**, our best ensemble = **0.4680**, noise floor ≈ 0.45.
`score.py` prints your number against the 0.5352 and 0.4680 anchors. This
holdout sample is a touch harder than the global average, so absolute numbers
run slightly high — **the relative ranking is what matters**: beat 0.5441 here
and you are beating the mean baseline; approach ~0.49 and you match the champion.

---

## Submission format (identical to the real contest)

Long-format parquet, one row per (compound × gene):

| column | dtype | notes |
|---|---|---|
| `compound` | str | holdout compound id (`user_compound_id`); see `holdout_active.csv` |
| `gene_id` | str | Ensembl gene id; the 12,995 scored genes (see `holdout_truth.parquet`) |
| `predicted_expression` | float | predicted mean **log2(CPM+1)**, **non-negative** |

For the **holdout** here: 180 compounds × 12,995 genes = **2,339,100 rows**.

For the **real contest** submission (`predictions.parquet` emailed to the
organizers): **1,064 test compounds × 12,995 genes = 13,826,680 rows**, same
columns, non-negative. The repo's scorer only validates the holdout, but the
format is byte-for-byte the format the judges ingest.

The scorer rejects submissions with NaN or negative predictions, and warns if
you omit any active holdout compounds (it then scores only the ones present).

---

## Make a baseline (works out of the box)

A mean-baseline submission is already committed at
`submissions/mean_baseline.parquet`. Regenerate it, or use it as a template:

```bash
python make_baseline.py                 # -> submissions/mean_baseline.parquet
python score.py submissions/mean_baseline.parquet
# -> mean wMSE (active subset) : 0.5441   (matches the anchor above)
```

To make your own submission, keep the exact `(compound, gene_id)` grid from
`holdout_truth.parquet` and replace `predicted_expression` with your model's
output. A minimal pattern:

```python
import pandas as pd
grid = pd.read_parquet("holdout_truth.parquet")[["compound", "gene_id"]]
grid["predicted_expression"] = my_model_predict(grid)   # non-negative log2(CPM+1)
grid.to_parquet("submissions/my_model.parquet", index=False)
```

---

## What's in the repo

| path | what |
|---|---|
| `holdout_truth.parquet` | real truth for the 180 holdout compounds (`compound, gene_id, expression`) |
| `holdout_weights.parquet` | real Mejia weights for those compounds (`gene_id, compound, weight`) |
| `holdout_active.csv` | active-subset flags (`compound, active`) — the compound IDs to predict |
| `submissions/mean_baseline.parquet` | starter mean-baseline submission |
| `score.py` | scores a submission with the official metric; writes `last_score.json` |
| `make_baseline.py` | regenerates the mean-baseline submission / a format template |
| `vendor/vcpi_prediction_contest/` | the official scorer (`metrics.py`), vendored |
| `.github/workflows/score.yml` | CI: scores the pushed submission, reports wMSE |
| `requirements.txt` | `numpy`, `pandas`, `pyarrow` |

## How the holdout was built (provenance)

- Holdout = a deterministic 180-compound subsample of the **validation split of
  scaffold fold 0** (`scaffold_folds(smiles, n_splits=5, seed=0)`, Bemis-Murcko
  grouping — the same split the model is validated on). These are **training**
  compounds, so committing their truth leaks nothing about the hidden test set.
- Truth = the project's `Y.npy` (per-compound mean log2(CPM+1) over the 12,995
  scored genes), sliced to the holdout rows.
- Weights = the official published Mejia weight matrix
  (`load_weights_matrix`), restricted to the holdout compounds. Each column sums
  to 1, exactly as the leaderboard uses them.
- Active flags use the project's definition: ≥5 genes with
  |expression − full-train per-gene mean| ≥ 0.5.

**Sanity check**: the official scorer reproduces the mean-baseline anchor on this
holdout at **0.5441** (vs the contest's global 0.5352) — see `make_baseline.py`
+ `score.py`. The vendored scorer matches the full official package to machine
precision.
