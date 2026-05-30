# ONBOARDING — everything a new Claude needs to contribute

Read `CLAUDE.md` first for the hard rules. This file is the deep dive.

---
## 1. The contest (what we're scored on)
- **AIxBio Builder Hackathon → VCPI Drug-seq Prediction Contest 2026** (Ginkgo "Build a Virtual Cell").
- **Fixed context:** every prediction is for **THP-1 cells, 24 h, 10 µM**. So this is NOT a
  cell-state foundation-model problem — it is **supervised regression: molecule (SMILES) → a
  fixed-context expression vector.**
- **Target:** for each compound × each scored gene, predict the **mean of `log2(CPM+1)`** across
  replicates. `CPM = 1e6 * count / total_counts`. Scored gene set = **12,995 genes** (`gene_filter`).
- **Train:** ~14,026 compounds (in `data/Y.npy`, rows = compounds in `Y_compounds.csv` order,
  cols = genes in `Y_genes.csv` order). **Test:** 1,064 held-out compounds (SMILES known; truth hidden).
- **Submission:** long parquet `compound, gene_id, predicted_expression` (non-negative,
  log2(CPM+1) scale), one row per (test compound × scored gene) = 1064×12995 = 13,826,680 rows.

## 2. The metric (drives every design choice)
- **wMSE(compound c)** = Σ_g `w[g,c]·(pred−truth)²`. Leaderboard = mean over **active** test compounds.
- **Mejia weights** `w[g,c]` (arXiv:2506.22641): t-statistic of gene g for compound c vs all other
  compounds → min-max → square → renormalize so each compound's weights **sum to 1**. The weights
  matrix is **published** and we have it. **Weights concentrate on each compound's *distinctive*
  genes** ⇒ to win you must predict each compound's **compound-specific deviation**, not the level.
- **Active subset** (what's actually scored): compounds with **≥5 DEGs at padj<0.05 AND |L2FC|≥0.5**.
  Counterintuitively the active subset is **harder** (wMSE rises with activity), not easier.
- **Anchors:** per-gene mean of train ≈ **0.5352** (mode-collapse baseline); a random real training
  profile ≈ 0.70 (**worse than the mean!**); truth = 0. ⇒ Useful range is 0 → ~0.5; predicting the
  mean is a strong safe floor; **guessing the wrong real profile is worse than the mean.**
- Our offline scorer (`run.py` `per_compound_wmse` / `fast_wmse`) matches the official
  `vcpi_prediction_contest.score_compounds` to **1e-16**.

## 3. The model (how the current pipeline works)
Core idea: **y(c) = μ + shrink · Δ(c)**.
- **μ** = per-gene baseline (the 0.5352 mean cell). With `--wcenter`, μ is the **Mejia-weighted**
  per-gene mean (metric-optimal constant) instead of the plain mean.
- **Δ(c)** = compound-specific deviation, predicted from chemical structure.
- **shrink** ∈ [0,1]: pull Δ̂ toward 0 (→ μ) when unsure — far-from-train compounds (low Tanimoto
  confidence) and per-gene unreliable directions get shrunk. This is the main wMSE lever: it caps
  downside on the ~67% of Δ that is noise while keeping gains where structure predicts Δ.

**Ensemble** (each member maps structure → latent Δ → genes; blended by **non-negative least
squares** against the Mejia weights, so a useless member gets weight 0 — adding members is safe):
- `knn` — Tanimoto kNN on ECFP (k, power tunable; best k=10, power=2).
- `knnemb` — cosine kNN on ChemBERTa embeddings (diversity).
- `ridge` — TruncatedSVD(128) → RidgeCV on whitened latent, clipped to train Δ range.
- `lgbm` — per-latent-component LightGBM (the **dominant** member). Tuned variants:
  `--lgbm-tuned` (800 trees), `--lgbm-tuned2` (1500 trees, lr 0.015, 63 leaves).
- `mlp` — torch deep-ensemble MLP on whitened latent (`--mlp --mlp-n N`, N seeds).
Then **per-gene reliability shrink** (`--pergene`): each gene's blended Δ scaled by a CV-optimal
factor in [0,1]; genes we can't predict → 0. Then **confidence shrink** by kNN distance.

**Features** (`featurize.py` + `embed.py`): ECFP4 + ECFP6 (2048 bits each) + 217 RDKit physchem
descriptors + **ChemBERTa-77M** mean-pooled embeddings. (MoLFormer-XL pending — see below.)

**Validation:** `cv_experiment()` in `run.py` — Bemis-Murcko scaffold 5-fold CV, scored with the
real per-compound Mejia weight matrix. `cmd_real()` then refits on all train and writes predictions.

## 4. Results so far (scaffold-CV, real Mejia weights; lower=better)
| step | wMSE |
|---|---|
| mean baseline | 0.5352 |
| + ensemble (knn+ridge+lgbm) | 0.4720 |
| + per-gene shrink | 0.4711 |
| + tuned kNN (k=10, pow2) | 0.4708 |
| + MLP deep-ensemble | 0.4694 |
| + tuned LightGBM 800 | 0.4686 |
| + LightGBM 1500 (`--lgbm-tuned2`) = **e13, current locked best** | **0.4680** |
| + weighted-center μ (`--wcenter`) = e14 | running (expected ~0.452–0.458) |

**Champion config:** `--lgbm --pergene --knn-k 10 --knn-power 2 --mlp --mlp-n 3 --lgbm-tuned2`
(+`--wcenter` if e14 confirms). Always check `coordination/BOARD.md` for the live best.

## 5. What's been tried and did NOT help (don't repeat without a new angle)
- **Drug–target/MOA features (ChEMBL/LINCS):** test compounds are **novel** — 0% appear in ChEMBL
  *or* LINCS (verified). No external DB can supply a direct test-compound measurement.
- **Metric-weighted loss (`--weighted`)**, **larger LightGBM (`--lgbm-big`)**, **MoLFormer on
  transformers 5.9** (silently failed to load → never actually tested): no gain.
- **Random-split CV:** optimistic, doesn't track the leaderboard. Use scaffold.

## 6. Open ideas worth trying — see `coordination/IDEAS.md` for the live, prioritized list
High level: MoLFormer-XL embeddings (now actually runnable on env-tahoex1); GDPx same-platform
transfer/pretraining (Ginkgo's own DRUG-seq, organizer-blessed); better shrinkage calibration;
target-space transforms; stacking variants. **Everything is NNLS-protected** so new ensemble
members can only help or be zeroed — but each must be **CV-validated on the active subset**.

## 7. External data status (verified)
- **LINCS L1000:** THP-1 *is* a LINCS cell line, but **0/1064 test compounds overlap** (exact &
  connectivity InChIKey). Metadata cached in `external/`. Only usable as encoder pretraining.
- **GDPx1** = A549, 1264 LOPAC compounds, 100/1000 nM, 24 h, **DRUG-seq** (same platform/timepoint!),
  raw UMI counts, ~6,860 genes; no SMILES in-file (LOPAC SMILES are public). **GDPx2** = 4 stromal
  cell types, 85 compounds, 6 doses, includes DESeq2 log2FC. Same lab/platform = best transfer source,
  but different cell type than THP-1, so value is pretraining the structure→Δ map (not direct signal).
- **Tahoe-100M** (410 GB local at `/nfs/roberts/scratch/pi_mg269/rag88/tahoe-100m`): 100 cancer
  lines, 379 drugs, no THP-1. Supplementary/pretraining only.

## 8. Key facts to never forget
- Submission must be **non-negative**, exactly 1064×12995 rows, join keys = test `compound` + `gene_id`.
- Test compounds are chemically **close** to train (median NN-Tanimoto ≈ 0.67) — so the real
  leaderboard should be ≥ as good as our scaffold-CV number.
- Judges also reward "beyond regression": uncertainty, interpretable gene programs (we have
  SVD→GSEA Hallmark: mTORC1, Inflammatory, TNF-α/NF-κB, p53, Myc), novel architecture. See
  `SUBMISSION_SUMMARY.md`.
