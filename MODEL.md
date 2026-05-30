# MODEL.md — how our VCPI Drug-seq model works & where we are

_Last updated: 2026-05-30. Teammate-facing. Code is in [`model/`](model/); the leaderboard
harness is the rest of this repo (see [README](README.md))._

---
## TL;DR — where we are right now
- **Best scaffold-CV wMSE = 0.4680** (vs the predict-the-mean baseline **0.5352** → **−12.6%**).
- A weighted-center refinement (`e14`) is finishing and is expected to land **~0.45**.
- **Floor is ~0.45.** A 5-way analysis showed **≈67% of the per-compound signal is irreducible
  noise**, so sub-0.40 is not reachable here — the game is squeezing the predictable ~33%.
- On the contest's **active subset** (what's actually scored) our model clearly beats the mean.
- Submission = `predictions.parquet`: 1,064 test compounds × 12,995 genes, non-negative
  log2(CPM+1), emailed to `datapoints@ginkgobioworks.com` by **5pm today**.

## The problem in one paragraph
Cell line, dose, and time are **fixed** (THP-1, 24 h, 10 µM). So this is **not** a cell-state
problem — it's **supervised regression: a molecule (SMILES) → its fixed-context transcriptome.**
For each unseen compound we predict the per-gene mean of `log2(CPM+1)` over 12,995 scored genes.
We have ~14,026 training compounds (measured) and 1,064 test compounds (SMILES only).

## The metric drives everything — wMSE
Per compound, `wMSE = Σ_g w[g,c]·(pred−truth)²`; the leaderboard averages this over **active**
compounds. The **Mejia weights** `w[g,c]` are published and concentrate on each compound's
**most distinctive genes** (t-stat vs all other compounds → min-max → square → renormalize to sum 1).
Consequences we exploit:
- Predicting the **global mean** is a strong, safe floor (0.5352). Guessing the **wrong** real
  profile is *worse* than the mean (~0.70). ⇒ Only deviate from the mean when confident.
- Weights live on **distinctive** genes ⇒ we must predict each compound's **deviation**, not the level.
- The **active subset is harder**, not easier (wMSE rises with activity) — so we tune on it directly.

Our offline scorer reproduces the official `vcpi_prediction_contest` scorer to **1e-16**, and this
repo's leaderboard uses the real published weights on a scaffold holdout — so our numbers track reality.

## The model: `y(c) = μ + shrink · Δ(c)`
We never predict the raw transcriptome; we predict the **deviation Δ from a baseline**, then **shrink
toward the baseline when unsure** — which is exactly what the metric rewards.

1. **μ (baseline)** — the per-gene mean across training compounds (the 0.5352 "average cell").
   With `--wcenter` (the `e14` refinement), μ is the **Mejia-weighted** per-gene mean — the
   metric-optimal constant — which validated as a ~−3% gain on its own.
2. **Δ(c) (the learnable part)** — the compound-specific change, predicted from chemical structure.
   We decompose Δ into a low-rank set of **gene programs** (perturbation response is ~33% low-rank,
   which is where the predictable signal lives) via truncated SVD.
3. **shrink ∈ [0,1]** — pull Δ̂ toward 0 (→ μ) when we're unsure. Two shrinks: a **per-gene
   reliability** shrink (genes we can't predict → 0) and a **confidence** shrink (compounds far from
   training in Tanimoto space → toward μ). This caps the downside on the noisy ~67% while keeping the
   gains where structure actually predicts Δ. **This is the single biggest wMSE lever.**

### The ensemble (blended by non-negative least squares)
Each member maps structure → latent Δ → genes, capturing a different structure→response relationship.
NNLS blends them against the Mejia weights, so a useless member simply gets weight 0 — **adding
members is safe** (it can only help or be ignored):
- **Tanimoto kNN** (ECFP, distance-weighted; best k=10, power 2) — strongest on near-analogs.
- **Embedding kNN** (cosine on ChemBERTa) — different neighbors → diversity.
- **SVD-latent Ridge** — linear low-rank structure (whitened, clipped to the train Δ range).
- **LightGBM** per latent component — the **dominant** member; tuned to 1500 trees (`--lgbm-tuned2`).
- **Deep-ensemble MLP** (multi-seed torch) — nonlinear, distinct inductive bias.

### Features
ECFP4 + ECFP6 Morgan fingerprints (2048 bits each) + 217 RDKit physicochemical descriptors +
**ChemBERTa-77M** chemical-language-model embeddings. (MoLFormer-XL embeddings are being added now —
see "In flight" below.)

### Validation
**Bemis-Murcko scaffold 5-fold CV** (random splits leak analogs and lie), scored with the **real
per-compound Mejia weight matrix**. This repo's holdout is the fold-0 validation set, so the
leaderboard here is exactly the split we develop against.

## Results (scaffold-CV, real Mejia weights; lower = better)
| step | wMSE | vs mean |
|---|---|---|
| mean baseline | 0.5352 | — |
| + ensemble (kNN+Ridge+LightGBM) | 0.4720 | −11.8% |
| + per-gene reliability shrink | 0.4711 | −11.9% |
| + tuned kNN (k=10, dist-weighted) | 0.4708 | −12.0% |
| + deep-ensemble MLP | 0.4694 | −12.3% |
| + tuned LightGBM (800 trees) | 0.4686 | −12.5% |
| **+ LightGBM 1500 trees (current best, `e13`)** | **0.4680** | **−12.6%** |
| + weighted-center μ (`e14`, finishing) | ~0.45 (expected) | — |

## What did NOT help (so we don't relitigate it)
- **Drug–target / MOA features:** verified **0/1064 test compounds appear in ChEMBL or LINCS** —
  they're novel chemical matter, so no external database can supply a direct measurement. Dead end
  for *direct* signal; MOA is captured implicitly through structure.
- **Metric-weighted loss, bigger LightGBM, MoLFormer on the wrong transformers version:** no gain.
- The real levers have been **ensemble diversity + shrinkage**, plus the weighted-center μ.

## In flight (parallel work streams, all NNLS-protected upside bets)
- **MoLFormer-XL embeddings** as an extra feature set / kNN space (the earlier attempt silently fell
  back to ChemBERTa due to a library-version issue; now being computed properly).
- **Shrinkage / blend / calibration sweep** on out-of-fold predictions (honest nested CV) — the
  cheapest place to find a real gain; composes with the weighted-center μ.
- **GDPx transfer** (Ginkgo's own DRUG-seq, A549) as encoder pretraining — *gated, awaiting an HF
  token*; cross-cell-line so a bounded shot.

## Beyond regression (for the judges)
- **Interpretable gene programs:** SVD of Δ → GSEA/Hallmark gives coherent biology — mTORC1,
  Inflammatory response, TNF-α/NF-κB (p≈8e-10), p53, Myc targets — exactly what you'd expect for
  drug perturbation of THP-1 monocytes (`model/report.py`).
- **Uncertainty:** per-compound confidence (kNN distance) + ensemble disagreement, calibrated; it
  correlates with error, which is what justifies the confidence shrink.

## How to run / reproduce (on the cluster, where the data + env live)
```bash
cd model
# champion config (writes artifacts/predictions.parquet):
python run.py real --lgbm --pergene --knn-k 10 --knn-power 2 --mlp --mlp-n 3 --lgbm-tuned2 --tag champion
# or submit to SLURM (32-core day partition, ~30 min):
sbatch --export=ALL,TAG=champion,FLAGS='--lgbm --pergene --knn-k 10 --knn-power 2 --mlp --mlp-n 3 --lgbm-tuned2' run_exp.sbatch
```
Notes: `config.py` has cluster-specific absolute paths (Yale Bouchet scratch) and the pipeline
**retrains from the contest data** (there's no single weights file — the "model" is this pipeline).
The live 13.8M-row `predictions.parquet` is ~112 MB (over GitHub's file limit), so it's not committed
here; regenerate it with the command above. To see our model's score on this repo's leaderboard, drop
a holdout-compound prediction into `submissions/` (see the README).

## File guide (`model/`)
- `run.py` — orchestrator: `cmd_real` (full pipeline → predictions), `cv_experiment` (scaffold CV),
  the wMSE scorer, shrinkage logic, CLI flags.
- `model.py` — the ensemble members (kNN, RidgeLatent, LGBMLatent, MLPLatent, KNNEmbModel), the NNLS
  blend, scaffold splitting, Tanimoto.
- `data_vcpi.py` — low-memory data loader (counts → log2(CPM+1) target).
- `featurize.py` / `embed.py` / `embed_molformer_gpu.py` — fingerprints + descriptors + LM embeddings.
- `report.py` — interpretability (gene programs, GSEA, calibration).
- `overnight_ctl.py` — experiment bookkeeping + best-tracking.
- `ONBOARDING_reference.md` — the deep technical reference.
