"""Orchestrator: CV experiments (synthetic now) + real prediction (when data lands).

Usage:
  python run.py access     # check token / dataset access
  python run.py synth      # end-to-end scaffold-CV on synthetic data (validates pipeline+scorer)
  python run.py real       # full pipeline -> predictions.parquet (needs training access)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import config
import featurize as F
import model as M


# --------------------------------------------------------------------------- #
def build_features(smiles, tag, use_emb=False, include_molformer=False, device="cpu"):
    feat = F.featurize(smiles, cache_dir=config.ARTIFACTS, tag=tag)
    fps = F.fp_objects(smiles, radius=2, nbits=2048)
    if use_emb:
        import embed
        emb = embed.embed_smiles(smiles, include_molformer=include_molformer,
                                 device=device, cache_dir=config.ARTIFACTS, tag=tag)
        feat = dict(feat)
        feat["desc"] = np.hstack([feat["desc"], emb.astype(np.float64)])
        feat["desc_names"] = list(feat["desc_names"]) + [f"emb{i}" for i in range(emb.shape[1])]
    return feat, fps


def assemble_X(feat, scaler):
    desc = scaler.transform(feat["desc"])
    return np.hstack([feat["ecfp4"].astype(np.float32),
                      feat["ecfp6"].astype(np.float32),
                      desc.astype(np.float32)])


def variance_weights(Ytrue: np.ndarray) -> np.ndarray:
    """Per-gene variance-over-compounds weights, normalized to sum 1.

    Matches vcpi_prediction_contest.compute_variance_weights (the default when
    no Mejia matrix is passed): genes x compounds var over compounds.
    """
    v = Ytrue.var(axis=0, ddof=0)
    tot = v.sum()
    return v / tot if tot > 0 else np.full(len(v), 1.0 / len(v))


def per_compound_wmse(Yhat, Ytrue, w, chunk=512):
    """Per-compound weighted MSE vector (length n). Chunked over compounds to
    avoid materializing a 182M-cell squared-error array at full contest scale."""
    n = Ytrue.shape[0]
    two_d = (getattr(w, "ndim", 1) == 2)
    out = np.empty(n, dtype=np.float64)
    for s in range(0, n, chunk):
        sl = slice(s, s + chunk)
        sq = (Yhat[sl] - Ytrue[sl]) ** 2
        wch = w[sl] if two_d else w[None, :]
        out[s:s + sq.shape[0]] = (sq * wch).sum(axis=1)
    return out


def fast_wmse(Yhat, Ytrue, w, chunk=512) -> float:
    """Mean per-compound weighted MSE (leaderboard aggregation over all rows)."""
    return float(per_compound_wmse(Yhat, Ytrue, w, chunk).mean())


def per_gene_shrink(blend, Dtrue, w, chunk=512):
    """CV-optimal per-gene shrink s_g in [0,1] minimizing weighted ||s_g*blend - Dtrue||.
    s_g = Σ_c w·blend·Dtrue / Σ_c w·blend²  (clipped). Genes we predict poorly (blend
    uncorrelated with truth) get s_g→0 = shrink toward the mean; reduces wMSE on noise."""
    g = blend.shape[1]
    num = np.zeros(g)
    den = np.zeros(g)
    two_d = getattr(w, "ndim", 1) == 2
    for s in range(0, blend.shape[0], chunk):
        sl = slice(s, s + chunk)
        wc = w[sl] if two_d else w[None, :]
        b, d = blend[sl], Dtrue[sl]
        num += (wc * b * d).sum(axis=0)
        den += (wc * b * b).sum(axis=0)
    return np.clip(np.where(den > 0, num / den, 0.0), 0.0, 1.0).astype(np.float32)


# --------------------------------------------------------------------------- #
def cv_experiment(smiles, Y, genes, n_splits=5, seed=0,
                  k_knn=20, knn_power=1.0, k_ridge=128, use_lgbm=True, k_lgbm=48,
                  use_mlp=False, mlp_n=1, use_knnemb=False, lgbm_tuned=False, lgbm_tuned2=False,
                  wcenter=False, weights_gene=None, weights_2d=None, use_emb=False,
                  include_molformer=False, weighted=False, pergene=False, tag="cv",
                  split="scaffold", verbose=True):
    """Out-of-fold scaffold CV. Returns dict of method -> wMSE and OOF Delta_hats."""
    n, g = Y.shape
    feat, fps = build_features(smiles, tag=tag, use_emb=use_emb,
                               include_molformer=include_molformer)
    from sklearn.preprocessing import StandardScaler

    emb_all = None
    if use_knnemb:
        import embed
        emb_all = embed.embed_smiles(smiles, cache_dir=config.ARTIFACTS, tag=tag).astype(np.float32)

    methods = (["knn", "ridge"] + (["lgbm"] if use_lgbm else []) + (["mlp"] if use_mlp else [])
               + (["knnemb"] if use_knnemb else []))
    oof = {m: np.zeros((n, g), dtype=np.float32) for m in methods}
    oof_mu = np.zeros((n, g), dtype=np.float32)
    oof_conf = np.zeros(n, dtype=np.float32)
    seen = np.zeros(n, dtype=bool)

    # Per-gene metric-aligned scaling: train Ridge/LightGBM on Delta*gscale so their
    # squared-error loss is weighted toward the genes the metric emphasizes, then
    # unscale. gscale = sqrt(per-gene importance / mean), clipped to [0.1, 10].
    gscale = None
    if weighted:
        if weights_2d is not None:
            gw = np.asarray(weights_2d, dtype=np.float64).mean(axis=0)
        elif weights_gene is not None:
            gw = np.asarray(weights_gene, dtype=np.float64)
        else:
            gw = variance_weights(Y)
        gw = np.maximum(gw, 0.0)
        gscale = np.clip(np.sqrt(gw / (gw.mean() + 1e-12)), 0.1, 10.0).astype(np.float32)

    if split == "random":
        from sklearn.model_selection import KFold
        folds = list(KFold(n_splits=n_splits, shuffle=True, random_state=seed)
                     .split(np.arange(len(smiles))))
    else:
        folds = list(M.scaffold_folds(smiles, n_splits=n_splits, seed=seed))
    for fold, (tr, va) in enumerate(folds):
        t0 = time.time()
        if wcenter and weights_2d is not None:   # Mejia-weighted per-gene center (metric-optimal constant)
            wt = np.asarray(weights_2d[tr], dtype=np.float64)
            mu = ((wt * Y[tr]).sum(axis=0) / (wt.sum(axis=0) + 1e-12)).astype(np.float32)
        else:
            mu = Y[tr].mean(axis=0)
        Dtr = Y[tr] - mu
        scaler = StandardScaler().fit(feat["desc"][tr])
        Xtr = assemble_X({k: feat[k][tr] if k in ("ecfp4", "ecfp6", "desc") else feat[k]
                          for k in feat}, scaler)
        Xva = assemble_X({k: feat[k][va] if k in ("ecfp4", "ecfp6", "desc") else feat[k]
                          for k in feat}, scaler)
        fps_tr = [fps[i] for i in tr]
        fps_va = [fps[i] for i in va]

        oof_mu[va] = mu
        oof_conf[va] = M.confidence(fps_va, fps_tr, topn=5)

        def _fit_pred(ModelCls, k, **kw):
            if gscale is not None:
                p = ModelCls(k=k, **kw).fit(Xtr, Dtr * gscale[None, :]).predict(Xva) / gscale[None, :]
                return np.clip(p, Dtr.min(axis=0), Dtr.max(axis=0))
            return ModelCls(k=k, **kw).fit(Xtr, Dtr).predict(Xva)

        lgbm_kw = (dict(n_estimators=1500, learning_rate=0.015, num_leaves=63) if lgbm_tuned2
                   else dict(n_estimators=800, learning_rate=0.03, num_leaves=63) if lgbm_tuned else {})
        oof["knn"][va] = M.KNNModel(k=k_knn, power=knn_power).fit(fps_tr, Dtr).predict(fps_va)
        oof["ridge"][va] = _fit_pred(M.RidgeLatent, k_ridge)
        if use_lgbm:
            oof["lgbm"][va] = _fit_pred(M.LGBMLatent, k_lgbm, **lgbm_kw)
        if use_mlp:
            oof["mlp"][va] = _fit_pred(M.MLPLatent, k_ridge, n_models=mlp_n)
        if use_knnemb:
            oof["knnemb"][va] = M.KNNEmbModel(k=k_knn, power=knn_power).fit(
                emb_all[tr], Dtr).predict(emb_all[va])
        seen[va] = True
        if verbose:
            print(f"  fold {fold}: train={len(tr)} val={len(va)} "
                  f"({time.time()-t0:.1f}s)")

    assert seen.all(), "some compounds never validated"
    if weights_2d is not None:
        w = weights_2d                      # (n_comp x n_gene) per-compound Mejia
    elif weights_gene is not None:
        w = weights_gene
    else:
        w = variance_weights(Y)

    # "Active" compounds: proxy for the leaderboard's ">=5 DEGs at padj<0.05 AND
    # |L2FC|>=0.5" filter -- >=5 genes deviating >=0.5 log2 units from the
    # population mean. The leaderboard scores ONLY active compounds, so we report
    # AND optimize on this subset (the mean baseline is especially weak here, so
    # our relative gain is larger and more representative of the real metric).
    active = (np.abs(Y - Y.mean(axis=0)) >= 0.5).sum(axis=1) >= 5
    sel = active if active.any() else np.ones(len(active), bool)

    def both(Yhat):
        pc = per_compound_wmse(Yhat, Y, w)
        return float(pc.mean()), float(pc[sel].mean())

    def act(Yhat):
        return float(per_compound_wmse(Yhat, Y, w)[sel].mean())

    res = {"n_active": int(active.sum()), "n_total": int(len(active))}
    res["mean_baseline"], res["mean_baseline_active"] = both(oof_mu)
    for m in methods:
        res[m], res[m + "_active"] = both(oof_mu + oof[m])

    model_deltas = [oof[m] for m in methods]
    Dtrue = Y - oof_mu
    w_sel = w[sel] if getattr(w, "ndim", 1) == 2 else w
    coef = M.blend_weights([d[sel] for d in model_deltas], Dtrue[sel], w_sel)
    res["blend_coef"] = {m: round(float(c), 4) for m, c in zip(methods, coef)}
    blend = sum(c * d for c, d in zip(coef, model_deltas))
    res["ensemble"], res["ensemble_active"] = both(oof_mu + blend)

    # Optional per-gene reliability shrink (CV-optimal s_g in [0,1]).
    sg = None
    if pergene:
        sg = per_gene_shrink(blend, Dtrue, w)
        res["ensemble_pergene"], res["ensemble_pergene_active"] = both(oof_mu + sg[None, :] * blend)
    blend_eff = (sg[None, :] * blend) if sg is not None else blend

    # Global + confidence-gated shrink, both tuned on the active subset.
    best_shrink, best = 1.0, act(oof_mu + blend_eff)
    for s in np.linspace(0, 1.5, 16):
        v = act(oof_mu + s * blend_eff)
        if v < best:
            best, best_shrink = v, s
    best_a, best_c = np.inf, act(oof_mu + best_shrink * blend_eff)   # inf = NO conf-shrink (baseline)
    for a in np.linspace(0.5, 6.0, 23):
        sc = np.clip(oof_conf * a, 0, 1)[:, None]
        v = act(oof_mu + best_shrink * sc * blend_eff)
        if v < best_c:
            best_c, best_a = v, a
    sc = (np.clip(oof_conf * best_a, 0, 1)[:, None] if np.isfinite(best_a)
          else np.ones((len(oof_conf), 1), dtype=np.float32))
    res["ensemble_shrink"], res["ensemble_shrink_active"] = both(oof_mu + best_shrink * sc * blend_eff)
    res["best_global_shrink"], res["best_conf_a"] = best_shrink, float(best_a)
    return res, dict(oof=oof, oof_mu=oof_mu, oof_conf=oof_conf, w=w, blend=blend,
                     coef=coef, methods=methods, active=active, sg=sg)


def _print_res(res):
    na, nt = res.get("n_active"), res.get("n_total")
    print(f"\n=== CV wMSE  (active set = {na}/{nt} compounds; leaderboard scores active only) ===")
    base_a = res.get("mean_baseline_active") or float("nan")
    order = ["mean_baseline", "knn", "ridge", "lgbm", "mlp", "knnemb", "ensemble", "ensemble_pergene", "ensemble_shrink"]
    print(f"  {'model':16s} {'wMSE(all)':>10s} {'wMSE(active)':>12s} {'vs-mean(act)':>13s}")
    for k in order:
        if k in res:
            a = res.get(k + "_active", float("nan"))
            d = (a - base_a) / base_a * 100 if base_a and base_a == base_a else 0.0
            print(f"  {k:16s} {res[k]:10.4f} {a:12.4f} {d:+12.1f}%")
    print(f"  blend_coef={res.get('blend_coef')}  shrink={res.get('best_global_shrink'):.2f} "
          f"conf_a={res.get('best_conf_a'):.2f}")


# --------------------------------------------------------------------------- #
def cmd_access():
    import os
    os.environ.setdefault("TVC_TOKEN", config.load_token() or "")
    import vcpi
    ds = vcpi.list_datasets()
    print(f"list_datasets -> shape {ds.shape}")
    if ds.shape[0]:
        print(ds)
    else:
        print("No datasets authorized yet (not a superuser). Re-run when access granted.")


def cmd_synth():
    import synth
    print("Building synthetic data on real test-compound fingerprints...")
    tc = config.test_compounds()
    d = synth.make_synth(tc["smiles"].tolist(), n_genes=2000, r=30, seed=0,
                         cache_dir=config.ARTIFACTS)
    print(f"compounds={len(d['compounds'])} genes={len(d['genes'])} "
          f"active={int(d['active'].sum())}")
    use_lgbm = "--lgbm" in sys.argv
    res, _ = cv_experiment(d["smiles"], d["Y"], d["genes"], n_splits=5,
                           use_lgbm=use_lgbm, k_lgbm=48,
                           weighted=("--weighted" in sys.argv),
                           pergene=("--pergene" in sys.argv),
                           use_mlp=("--mlp" in sys.argv))
    _print_res(res)

    # Confirm fast_wmse matches the official scorer on the mean baseline.
    mu = d["Y"].mean(axis=0)
    Yhat = np.repeat(mu[None, :], len(d["compounds"]), axis=0)
    off = M.wmse_score(Yhat, d["compounds"], d["genes"],
                       M.matrix_to_long(d["Y"], d["compounds"], d["genes"], M.EXPR_COL),
                       weights=None)
    fast = fast_wmse(Yhat, d["Y"], variance_weights(d["Y"]))
    print(f"\nscorer check (mean baseline): official={off:.4f} fast={fast:.4f} "
          f"diff={abs(off-fast):.2e}")


def _mejia_w2d(genes, compounds):
    """(n_comp x n_gene) Mejia weights aligned to `compounds`; variance-fallback
    for any compound missing from the weight matrix (so all are still scored)."""
    W = config.weights_matrix()                      # genes x train_compounds
    Wsub = W.reindex(index=genes, columns=compounds)  # NaN where missing
    arr = Wsub.to_numpy(dtype=np.float32).T          # (n_comp x n_gene)
    miss = np.isnan(arr).any(axis=1)
    if miss.any():
        print(f"  {int(miss.sum())} compounds absent from Mejia matrix -> variance fallback")
    return arr, miss


def cmd_real(use_lgbm=False, use_emb=True, write=True, bracket=True,
             weighted=False, lgbm_k=32, include_molformer=False, pergene=False,
             knn_k=20, knn_power=1.0, use_mlp=False, mlp_n=1, use_knnemb=False,
             lgbm_tuned=False, lgbm_tuned2=False, wcenter=False, out_tag=""):
    """Full real pipeline -> predictions.parquet. Needs cached training data."""
    import data_vcpi
    from sklearn.preprocessing import StandardScaler
    sfx = f"_{out_tag}" if out_tag else ""    # per-experiment output suffix (parallel-safe)

    if (config.DATA / "Y.npy").exists():
        Y, smiles, compounds, genes = data_vcpi.load_cached()
    else:
        Y, smiles, compounds, genes = data_vcpi.download_and_build()

    # Per-compound Mejia weights for CV; fall back to variance for missing ones.
    w2d, miss = _mejia_w2d(genes, compounds)
    if miss.any():
        vw = variance_weights(Y)
        w2d[miss] = vw[None, :]

    print(f"\n[CV] scaffold CV (weighted={weighted} lgbm_k={lgbm_k} molformer={include_molformer})")
    res, oof = cv_experiment(smiles, Y, genes, n_splits=5, use_lgbm=use_lgbm, k_lgbm=lgbm_k,
                             use_mlp=use_mlp, mlp_n=mlp_n, use_knnemb=use_knnemb,
                             lgbm_tuned=lgbm_tuned, lgbm_tuned2=lgbm_tuned2, wcenter=wcenter,
                             k_knn=knn_k, knn_power=knn_power,
                             weights_2d=w2d, use_emb=use_emb, include_molformer=include_molformer,
                             weighted=weighted, pergene=pergene, tag="real_train", split="scaffold")
    _print_res(res)
    try:  # uncertainty data for the report (non-fatal -- must not block the submission)
        wmse_oof = per_compound_wmse(oof["oof_mu"] + oof["blend"], Y, oof["w"])
        pd.DataFrame({"compound": compounds, "confidence": oof["oof_conf"],
                      "wmse_oof": wmse_oof, "active": oof["active"]}
                     ).to_csv(config.ARTIFACTS / f"cv_uncertainty{sfx}.csv", index=False)
        np.save(config.ARTIFACTS / "mu.npy", Y.mean(axis=0))
    except Exception as e:
        print(f"  [warn] cv_uncertainty save failed (non-fatal): {e}")
    sg_final = oof.get("sg"); coef = list(oof["coef"]); del oof   # keep blend wts + per-gene shrink
    if bracket:
        print("\n[CV-random] optimistic bracket (random split, knn+ridge) -- closer to test similarity")
        res_r, oof_r = cv_experiment(smiles, Y, genes, n_splits=5, use_lgbm=False,
                                     weights_2d=w2d, use_emb=use_emb, tag="real_train", split="random")
        _print_res(res_r); del oof_r
    gscale_final = None
    if weighted:
        gw = np.maximum(np.asarray(w2d, dtype=np.float64).mean(axis=0), 0.0)
        gscale_final = np.clip(np.sqrt(gw / (gw.mean() + 1e-12)), 0.1, 10.0).astype(np.float32)
    mu_w_final = None
    if wcenter:                              # Mejia-weighted per-gene center over all training compounds
        wt = np.asarray(w2d, dtype=np.float64)
        mu_w_final = ((wt * Y).sum(axis=0) / (wt.sum(axis=0) + 1e-12)).astype(np.float32)
    del w2d

    # ---- Fit final models on ALL training, predict the 1,064 test compounds ----
    print("\n[FIT] training final models on all compounds; predicting test set")
    test = config.test_compounds()
    test_ids = test["compound"].astype(str).tolist()
    test_smiles = test["smiles"].tolist()

    feat_tr, fps_tr = build_features(smiles, tag="real_train", use_emb=use_emb,
                                     include_molformer=include_molformer)
    feat_te, fps_te = build_features(test_smiles, tag="real_test", use_emb=use_emb,
                                     include_molformer=include_molformer)
    scaler = StandardScaler().fit(feat_tr["desc"])
    Xtr = assemble_X(feat_tr, scaler)
    Xte = assemble_X(feat_te, scaler)
    mu = mu_w_final if mu_w_final is not None else Y.mean(axis=0)
    D = Y - mu

    def _fp(ModelCls, k, **kw):
        if gscale_final is not None:
            p = ModelCls(k=k, **kw).fit(Xtr, D * gscale_final[None, :]).predict(Xte) / gscale_final[None, :]
            return np.clip(p, D.min(axis=0), D.max(axis=0))
        return ModelCls(k=k, **kw).fit(Xtr, D).predict(Xte)

    preds = []
    preds.append(M.KNNModel(k=knn_k, power=knn_power).fit(fps_tr, D).predict(fps_te))
    preds.append(_fp(M.RidgeLatent, 128))
    if use_lgbm:
        lgbm_kw = (dict(n_estimators=1500, learning_rate=0.015, num_leaves=63) if lgbm_tuned2
                   else dict(n_estimators=800, learning_rate=0.03, num_leaves=63) if lgbm_tuned else {})
        preds.append(_fp(M.LGBMLatent, lgbm_k, **lgbm_kw))
    if use_mlp:
        preds.append(_fp(M.MLPLatent, 128, n_models=mlp_n))
    if use_knnemb:
        import embed
        emb_tr = embed.embed_smiles(smiles, cache_dir=config.ARTIFACTS, tag="real_train").astype(np.float32)
        emb_te = embed.embed_smiles(test_smiles, cache_dir=config.ARTIFACTS, tag="real_test").astype(np.float32)
        preds.append(M.KNNEmbModel(k=knn_k, power=knn_power).fit(emb_tr, D).predict(emb_te))
    blend = sum(c * p for c, p in zip(coef, preds))   # coef from CV (computed above)
    if sg_final is not None:                          # apply CV-fit per-gene shrink
        blend = sg_final[None, :] * blend

    conf = M.confidence(fps_te, fps_tr, topn=5)
    s_global = res.get("best_global_shrink", 1.0)
    a_conf = res.get("best_conf_a", float("inf"))
    conf_factor = np.clip(conf * a_conf, 0, 1) if np.isfinite(a_conf) else np.ones_like(conf)
    shrink = (s_global * conf_factor)[:, None]
    Yhat = np.clip(mu[None, :] + shrink * blend, 0.0, None)

    try:  # test-side uncertainty for the report (non-fatal)
        disagree = (np.stack(preds, 0).std(axis=0).mean(axis=1) if len(preds) > 1
                    else np.zeros(len(test_ids)))
        pd.DataFrame({"compound": test_ids, "confidence": conf, "disagreement": disagree,
                      "shrink": shrink.ravel()}).to_csv(
                          config.ARTIFACTS / f"test_uncertainty{sfx}.csv", index=False)
    except Exception as e:
        print(f"  [warn] test_uncertainty save failed (non-fatal): {e}")

    sub = M.matrix_to_long(Yhat, test_ids, genes, M.PRED_COL)
    n_expected = len(test_ids) * len(genes)
    assert len(sub) == n_expected, f"rows {len(sub)} != {n_expected}"
    assert sub[M.PRED_COL].notna().all() and (sub[M.PRED_COL] >= 0).all()
    if write:
        out = config.ARTIFACTS / f"predictions{sfx}.parquet"
        sub.to_parquet(out, index=False)
        print(f"[WROTE] {out}  rows={len(sub)}  compounds={len(test_ids)}  genes={len(genes)}")
    return sub


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "synth"
    if cmd == "real":
        _tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else ""
        cmd_real(use_lgbm=("--lgbm" in sys.argv or "--lgbm-big" in sys.argv),
                 use_emb=("--noemb" not in sys.argv),
                 weighted=("--weighted" in sys.argv),
                 lgbm_k=(96 if "--lgbm-big" in sys.argv else 32),
                 include_molformer=("--molformer" in sys.argv),
                 pergene=("--pergene" in sys.argv),
                 use_mlp=("--mlp" in sys.argv),
                 use_knnemb=("--knnemb" in sys.argv),
                 lgbm_tuned=("--lgbm-tuned" in sys.argv),
                 lgbm_tuned2=("--lgbm-tuned2" in sys.argv),
                 wcenter=("--wcenter" in sys.argv),
                 mlp_n=(int(sys.argv[sys.argv.index("--mlp-n") + 1]) if "--mlp-n" in sys.argv else 1),
                 knn_k=(int(sys.argv[sys.argv.index("--knn-k") + 1]) if "--knn-k" in sys.argv else 20),
                 knn_power=(float(sys.argv[sys.argv.index("--knn-power") + 1]) if "--knn-power" in sys.argv else 1.0),
                 bracket=("--nobracket" not in sys.argv),
                 out_tag=_tag)
    else:
        {"access": cmd_access, "synth": cmd_synth}.get(cmd, cmd_synth)()
