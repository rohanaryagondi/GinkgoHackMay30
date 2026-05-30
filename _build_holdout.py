"""Build the scaffold-holdout leaderboard artifacts for GinkgoHackMay30.

These derive ONLY from TRAINING data (truth known), held out by Bemis-Murcko
scaffold (validation set of scaffold fold 0), so committing them is fine — they
contain no hidden test-compound truth.

The full fold-0 validation set is ~2806 compounds; we deterministically
subsample N_HOLD of them so the committed parquets stay small (<50MB) and the
build stays inside the 4GB session-node memory budget. The subsample is still a
clean scaffold holdout (every holdout compound's Bemis-Murcko scaffold is absent
from the train side of fold 0).

Outputs (written into the repo root):
  holdout_truth.parquet    long: compound, gene_id, expression
  holdout_weights.parquet  long: gene_id, compound, weight  (real Mejia weights)
  holdout_active.csv        compound, active (bool)
  submissions/mean_baseline.parquet  per-gene mean prediction for every holdout compound

Memory discipline (4GB cap): Y.npy is mmap'd and only holdout rows are sliced;
the 365MB Mejia weights parquet is read with column projection (only the holdout
compounds + gene_id), never fully materialized.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

PROJ = Path("/home/rag88/scratch_pi_mg269/rag88/vcpi-contest")
REPO = Path("/home/rag88/scratch_pi_mg269/rag88/GinkgoHackMay30")
sys.path.insert(0, str(PROJ / "code"))

import config  # noqa: E402
import model as M  # noqa: E402

SEED = 0          # matches cv_experiment(seed=0) -> scaffold_folds default seed
N_SPLITS = 5
FOLD = 0          # use validation set of fold 0 as the holdout pool
N_HOLD = 180      # subsample size (task target ~150-200)
SUBSAMPLE_SEED = 42

WEIGHTS_PARQUET = "/home/rag88/.cache/vcpi-prediction-contest/weights-86ca750389838eb5.parquet"

# ---- Load training metadata (compounds, genes, smiles) in _attach_smiles order ----
comps = pd.read_csv(config.DATA / "Y_compounds.csv")["compound"].astype(str).tolist()
genes = pd.read_csv(config.DATA / "Y_genes.csv")["gene_id"].astype(str).tolist()
chem = pd.read_parquet(config.DATA / "train_chemistry.parquet")
smap = dict(zip(chem["user_compound_id"].astype(str), chem["smiles"].astype(str)))
keep = [i for i, c in enumerate(comps)
        if c in smap and isinstance(smap[c], str) and smap[c] not in ("", "None", "nan")]
assert keep == list(range(len(comps))), "unexpected: some compounds lack SMILES; index map would shift"
smiles = [smap[c] for c in comps]
print(f"train: {len(comps)} compounds, {len(genes)} genes", flush=True)

# ---- Scaffold fold-0 validation pool ----
folds = list(M.scaffold_folds(smiles, n_splits=N_SPLITS, seed=SEED))
tr_idx, va_idx = folds[FOLD]
va_idx = np.sort(np.asarray(va_idx))
print(f"scaffold fold {FOLD} val pool: {len(va_idx)} compounds", flush=True)

# ---- Deterministic subsample to N_HOLD ----
rng = np.random.default_rng(SUBSAMPLE_SEED)
pick = np.sort(rng.choice(va_idx, size=min(N_HOLD, len(va_idx)), replace=False))
hold_comps = [comps[i] for i in pick]
print(f"holdout (subsampled): {len(hold_comps)} compounds", flush=True)

# ---- Truth: slice ONLY holdout rows from mmap'd Y (never load full Y) ----
Ymm = np.load(config.DATA / "Y.npy", mmap_mode="r")
Yhold = np.ascontiguousarray(Ymm[pick, :]).astype(np.float32)   # (n_hold x n_gene)

# Full-train per-gene mean mu_full, computed by streaming chunks of the mmap
# (memory-safe: never materializes the whole 729MB matrix in RAM at once).
# This is the population reference the contest uses for the "active" filter and
# is the proper mode-collapse baseline (predict the train mean for every compound).
n_rows = Ymm.shape[0]
acc = np.zeros(Ymm.shape[1], dtype=np.float64)
CH = 1000
for s in range(0, n_rows, CH):
    acc += np.asarray(Ymm[s:s + CH], dtype=np.float64).sum(axis=0)
mu_full = (acc / n_rows).astype(np.float32)
del Ymm, acc
print(f"Yhold {Yhold.shape} {Yhold.dtype}; mu_full computed over {n_rows} train rows", flush=True)

truth_long = (pd.DataFrame(Yhold, index=pd.Index(hold_comps, name="compound"),
                           columns=pd.Index(genes, name="gene_id"))
              .reset_index()
              .melt(id_vars="compound", var_name="gene_id", value_name="expression"))
truth_long["expression"] = truth_long["expression"].astype(np.float32)
truth_long.to_parquet(REPO / "holdout_truth.parquet", index=False)
print(f"wrote holdout_truth.parquet rows={len(truth_long)}", flush=True)

# ---- Real Mejia weights for the holdout compounds (column-projected read) ----
schema_names = pq.ParquetFile(WEIGHTS_PARQUET).schema_arrow.names
present = [c for c in hold_comps if c in schema_names]
# Project the holdout compound columns + the gene_id index column. Including
# gene_id makes pyarrow restore it as the named DataFrame index.
Wtbl = pq.read_table(WEIGHTS_PARQUET, columns=present + ["gene_id"])
Wdf = Wtbl.to_pandas()
if Wdf.index.name != "gene_id" and "gene_id" in Wdf.columns:
    Wdf = Wdf.set_index("gene_id")
Wdf.index = Wdf.index.astype(str)
Wdf.index.name = "gene_id"
assert Wdf.index[:1].tolist()[0].startswith("ENSG"), "gene_id index not restored correctly"
Wsub = Wdf.reindex(index=genes, columns=hold_comps)   # NaN where a compound is missing
del Wtbl, Wdf
miss = Wsub.isna().any(axis=0)
if miss.any():
    print(f"  {int(miss.sum())} holdout compounds absent from Mejia matrix -> variance fallback", flush=True)
    v = Yhold.var(axis=0, ddof=0)
    vw = (v / v.sum()).astype(np.float32) if v.sum() > 0 else np.full(len(genes), 1.0 / len(genes), np.float32)
    for c in Wsub.columns[miss.values]:
        Wsub[c] = vw
Wsub = Wsub.astype(np.float32)
weights_long = (Wsub.reset_index()
                .melt(id_vars="gene_id", var_name="compound", value_name="weight"))
weights_long["weight"] = weights_long["weight"].astype(np.float32)
weights_long.to_parquet(REPO / "holdout_weights.parquet", index=False)
print(f"wrote holdout_weights.parquet rows={len(weights_long)}  "
      f"(per-compound weight sums mean={float(Wsub.sum(axis=0).mean()):.4f})", flush=True)

# ---- Active subset (same definition run.py uses), vs the FULL-train mean ----
# run.py: active = (|Y - Y.mean(axis=0)| >= 0.5).sum(axis=1) >= 5, where the mean
# is the population (all-train) per-gene mean. We use mu_full so each holdout
# compound's active flag matches how it would be classified in the full corpus.
active = (np.abs(Yhold - mu_full[None, :]) >= 0.5).sum(axis=1) >= 5
active_df = pd.DataFrame({"compound": hold_comps, "active": active})
active_df.to_csv(REPO / "holdout_active.csv", index=False)
print(f"wrote holdout_active.csv  n_active={int(active.sum())}/{len(hold_comps)}", flush=True)

# ---- Baseline submission: full-train per-gene mean μ for every holdout compound ----
# This is the canonical mode-collapse baseline (predict the train population mean).
mu_pred = np.repeat(mu_full[None, :], len(hold_comps), axis=0).astype(np.float32)
base_long = (pd.DataFrame(mu_pred, index=pd.Index(hold_comps, name="compound"),
                          columns=pd.Index(genes, name="gene_id"))
             .reset_index()
             .melt(id_vars="compound", var_name="gene_id", value_name="predicted_expression"))
base_long["predicted_expression"] = base_long["predicted_expression"].astype(np.float32)
(REPO / "submissions").mkdir(exist_ok=True)
base_long.to_parquet(REPO / "submissions" / "mean_baseline.parquet", index=False)
print(f"wrote submissions/mean_baseline.parquet rows={len(base_long)}", flush=True)

# ---- Sanity check: official scorer on the mean baseline (active subset) ----
from vcpi_prediction_contest import score_compounds, aggregate_leaderboards  # noqa: E402
sel = active_df.set_index("compound")["active"]
act_ids = [c for c in hold_comps if sel[c]]
truth_act = truth_long[truth_long["compound"].isin(act_ids)]
pred_act = base_long[base_long["compound"].isin(act_ids)]
w_act = Wsub[act_ids]
per = score_compounds(truth_act, pred_act, gene_filter=genes, weights=w_act)
agg = aggregate_leaderboards(per)
print("\n=== SANITY: official scorer, mean baseline, ACTIVE subset ===", flush=True)
print(f"  mean wMSE = {agg['wmse_mean']:.4f}  over n_active={agg['n_compounds']} (anchor ~0.5352)", flush=True)

per_all = score_compounds(truth_long, base_long, gene_filter=genes, weights=Wsub)
agg_all = aggregate_leaderboards(per_all)
print(f"  mean wMSE = {agg_all['wmse_mean']:.4f}  over ALL n={agg_all['n_compounds']} holdout compounds", flush=True)
