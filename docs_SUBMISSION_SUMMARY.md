# VCPI Drug-seq Prediction — Submission Summary
*(THP-1, 24 h, 10 µM; predict per-gene mean log2(CPM+1) for unseen compounds)*

## TL;DR
We predict a held-out compound's transcriptome as **y = μ + shrink·Δ(structure)**: the shared
THP-1 baseline μ plus a **compound-specific deviation Δ** learned from chemical structure, then
**shrunk toward the mean when we're unsure** (novel chemotype or unreliable gene). A diverse
ensemble + per-gene reliability shrinkage drives the scaffold-CV ensemble wMSE from the
mode-collapse baseline **0.5352 → 0.4686 (−12.5%)** (scored with the official Mejia weights).

## Why this framing is scientifically sound
Cell line / dose / time are **fixed**, so this is not a cell-state problem — it's
**molecule → transcriptional-change regression**. We model *changes* (Δ) on a baseline, exactly as
the brief describes, and decompose Δ into a low-rank set of **gene programs** (perturbation
response is ~33% low-rank), which is where the predictable signal lives.

## Method
- **Features**: ECFP4/ECFP6 Morgan fingerprints + 217 RDKit physicochemical descriptors +
  **ChemBERTa** chemical-language-model embeddings.
- **Diverse ensemble** (each captures a different structure→Δ relationship), blended by
  **non-negative least squares** against the official Mejia weights:
  - chemical-similarity **kNN** (Tanimoto, distance-weighted) — exploits near-analogs
  - **embedding-space kNN** (cosine) — different neighbors → diversity
  - **SVD-latent Ridge** — linear low-rank structure
  - **LightGBM** on latent programs — nonlinear (the dominant member)
  - **deep-ensemble MLP** (multi-seed) — nonlinear, distinct inductive bias
- **Per-gene reliability shrinkage**: each gene's predicted Δ is scaled by a CV-optimal factor in
  [0,1] — genes we can't predict are shrunk toward the mean (cuts wMSE on the ~67% noise).
- **Confidence shrinkage**: compounds far from the training set (low Tanimoto) are shrunk toward μ.
- **Validation**: scaffold-split (Bemis-Murcko) CV scored with the **exact published Mejia weights**
  — our offline scorer matches the official `score_compounds` to 1e-16.

## Results (scaffold-CV, real Mejia weights; lower = better)
| | wMSE | vs mean |
|---|---|---|
| mean baseline (predict average cell) | 0.5352 | — |
| + ensemble (kNN+Ridge+LightGBM) | 0.4720 | −11.8% |
| + per-gene shrink | 0.4711 | −11.9% |
| + tuned kNN (k=10, dist-weighted) | 0.4708 | −12.0% |
| + MLP (deep ensemble) | 0.4694 | −12.3% |
| + tuned LightGBM (800 trees) | **0.4686** | **−12.5%** |

On the **active subset** (the leaderboard's scored set) the gain is larger (mean baseline is weakest
on active compounds). Test compounds are chemically close to training (median NN-Tanimoto 0.67), so
the real leaderboard should be at least this good.

## Interpretable gene programs (old-school comp-bio)
SVD of Δ → perturbation programs; GSEA/Enrichr (MSigDB Hallmark) annotates them with coherent
biology: **mTORC1 signaling, Inflammatory response, TNF-α/NF-κB (p≈8e-10), p53, Myc targets** —
exactly the pathways expected for drug perturbation of THP-1 monocytes. (`artifacts/report/`)

## Uncertainty
Per-compound confidence (kNN distance) + ensemble disagreement; confidence correlates with error,
justifying the confidence-based shrinkage. Calibration plot in `artifacts/report/`.

## Honest negative results (what did NOT help)
- **Drug–target/MOA features**: 0% of test compounds are annotatable (novel library) → not viable;
  MOA signal is captured implicitly via structure instead.
- **Metric-weighted loss, larger LightGBM, MoLFormer-XL**: no gain (weights ~uniform per gene;
  capacity saturated; MoLFormer incompatible with transformers 5.9). The real lever was **ensemble
  diversity** + per-gene shrinkage.
- **Ceiling**: ~67% of Δ is irreducible noise, so absolute gains over the mean are inherently modest.

**Submission**: `artifacts/predictions.parquet` — 1,064 compounds × 12,995 genes, non-negative
log2(CPM+1), one row per (compound, gene_id).
