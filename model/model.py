"""Core modeling for compound -> THP-1 expression.

Design (exploits the metric):
  y(c) = mu + Delta(c).  mu = per-gene mean over train compounds (the ~0.507
  mode-collapse baseline). We model the compound-specific deviation Delta(c)
  from molecular structure, then SHRINK Delta_hat toward 0 when the query is
  far from the training set (confidence = max Tanimoto similarity), so we never
  do worse than the mean on hard/novel compounds.

Models (ensemble):
  - KNNModel        : Tanimoto-weighted average of neighbors' Delta (full gene space)
  - RidgeLatent     : SVD(Delta) -> Ridge(X -> latent) -> decode
  - LGBMLatent      : SVD(Delta) -> per-component LightGBM -> decode
Blend weights + shrinkage are tuned on scaffold-split CV against the exact
Mejia-weighted wMSE (score_compounds).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from vcpi_prediction_contest import score_compounds, aggregate_leaderboards

import featurize as F

GENE_COL, COMPOUND_COL, EXPR_COL, PRED_COL = "gene_id", "compound", "expression", "predicted_expression"


# --------------------------------------------------------------------------- #
# Long/wide helpers
# --------------------------------------------------------------------------- #
def matrix_to_long(M: np.ndarray, compounds, genes, value_col: str) -> pd.DataFrame:
    """(n_compound x n_gene) matrix -> long (compound, gene_id, value_col)."""
    df = pd.DataFrame(M, index=pd.Index(list(compounds), name=COMPOUND_COL),
                      columns=pd.Index(list(genes), name=GENE_COL))
    return df.reset_index().melt(id_vars=COMPOUND_COL, var_name=GENE_COL, value_name=value_col)


# --------------------------------------------------------------------------- #
# Scaffold split (generalization to unseen chemotypes)
# --------------------------------------------------------------------------- #
def murcko_scaffolds(smiles_list) -> list[str]:
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    out = []
    for s in smiles_list:
        m = Chem.MolFromSmiles(str(s))
        if m is None:
            out.append("__invalid__")
            continue
        try:
            scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
        except Exception:
            scaf = ""
        out.append(scaf if scaf else f"__single__{len(out)}")
    return out


def scaffold_folds(smiles_list, n_splits=5, seed=0):
    """Yield (train_idx, val_idx) grouping by Bemis-Murcko scaffold."""
    scaf = murcko_scaffolds(smiles_list)
    # GroupKFold is deterministic; shuffle group->fold by seeding via a permutation of unique scaffolds.
    uniq = list(dict.fromkeys(scaf))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq))
    remap = {u: int(perm[i]) for i, u in enumerate(uniq)}
    groups = np.array([remap[s] for s in scaf])
    gkf = GroupKFold(n_splits=n_splits)
    yield from gkf.split(np.zeros(len(smiles_list)), groups=groups)


# --------------------------------------------------------------------------- #
# Feature assembly
# --------------------------------------------------------------------------- #
class FeatureSpace:
    """Holds fingerprints (for ML) + fp objects (for Tanimoto) for a compound set."""

    def __init__(self, smiles, cache_dir, tag):
        self.smiles = [str(s) for s in smiles]
        self.feat = F.featurize(self.smiles, cache_dir=cache_dir, tag=tag)
        self.fps = F.fp_objects(self.smiles, radius=2, nbits=2048)
        self._scaler = None

    def ml_matrix(self, scaler: StandardScaler | None = None, fit=False):
        """Concat [ecfp4, ecfp6, standardized descriptors]."""
        desc = self.feat["desc"]
        if fit:
            self._scaler = StandardScaler().fit(desc)
            scaler = self._scaler
        if scaler is not None:
            desc = scaler.transform(desc)
        return np.hstack([self.feat["ecfp4"].astype(np.float32),
                          self.feat["ecfp6"].astype(np.float32),
                          desc.astype(np.float32)]), scaler


# --------------------------------------------------------------------------- #
# Models: fit on Delta (n_compound x n_gene), predict Delta
# --------------------------------------------------------------------------- #
class KNNModel:
    def __init__(self, k=20, power=1.0):
        self.k, self.power = k, power

    def fit(self, train_fps, Delta: np.ndarray):
        self.train_fps = train_fps
        self.Delta = Delta
        return self

    def predict(self, query_fps):
        sim = F.tanimoto_matrix(query_fps, self.train_fps)  # (q, train)
        out = np.zeros((sim.shape[0], self.Delta.shape[1]), dtype=np.float32)
        k = min(self.k, sim.shape[1])
        for i in range(sim.shape[0]):
            row = sim[i]
            idx = np.argpartition(row, -k)[-k:]
            w = row[idx] ** self.power
            if w.sum() <= 0:
                continue
            w = w / w.sum()
            out[i] = w @ self.Delta[idx]
        return out


class RidgeLatent:
    """SVD(Delta) -> RidgeCV(X -> whitened latent) -> decode.

    Latent targets are whitened to unit variance so the ridge penalty is
    meaningful and per-target alpha is chosen by efficient LOO-CV. (An
    un-whitened SVD target with a tiny fixed alpha extrapolates wildly when
    p >> n -- the failure mode that blew this model up at first.)
    """
    def __init__(self, k=128, alphas=(1e2, 1e3, 1e4, 1e5, 1e6)):
        self.k, self.alphas = k, alphas

    def fit(self, X: np.ndarray, Delta: np.ndarray):
        self.svd = TruncatedSVD(n_components=min(self.k, min(Delta.shape) - 1), random_state=0)
        Z = self.svd.fit_transform(Delta)            # (n, k)
        self.zmu = Z.mean(axis=0)
        self.zsd = Z.std(axis=0) + 1e-8
        Zn = (Z - self.zmu) / self.zsd
        # Single global alpha (no rogue per-target pick that overfits train but
        # extrapolates wildly on scaffold-distinct folds).
        self.ridge = RidgeCV(alphas=self.alphas, alpha_per_target=False).fit(X, Zn)
        # Clip predictions to the per-gene training deviation range -- a
        # principled, wMSE-safe guard against p>>n extrapolation blow-ups.
        self.dmin = Delta.min(axis=0)
        self.dmax = Delta.max(axis=0)
        return self

    def predict(self, X: np.ndarray):
        Zn = self.ridge.predict(X)
        Z = Zn * self.zsd + self.zmu
        return np.clip(Z @ self.svd.components_, self.dmin, self.dmax)   # (q, n_gene)


def blend_weights(model_deltas, Delta_true, w, chunk=512):
    """Non-negative weights minimizing the (Mejia-)weighted SSE of the blend.

    model_deltas: list of (n_comp x n_gene). w: per-gene (n_gene,) or per-compound
    (n_comp x n_gene). A useless model gets ~0, so the blend never does worse
    than dropping it.

    Memory-safe: accumulates the M x M weighted Gram G = AᵀA and c = Aᵀb over
    compound chunks (never materializes the 182M-row design matrix), then solves
    the NNLS on a Cholesky factor (argmin_{x>=0} ||L^T x - L^{-1}c|| == ||Ax-b||).
    """
    M = len(model_deltas)
    n = Delta_true.shape[0]
    G = np.zeros((M, M))
    c = np.zeros(M)
    two_d = getattr(w, "ndim", 1) == 2
    for s in range(0, n, chunk):
        sl = slice(s, s + chunk)
        wch = w[sl] if two_d else w[None, :]
        Dt = Delta_true[sl]
        Ds = [d[sl] for d in model_deltas]
        for i in range(M):
            c[i] += float((wch * Ds[i] * Dt).sum())
            for j in range(i, M):
                G[i, j] += float((wch * Ds[i] * Ds[j]).sum())
    G = G + G.T - np.diag(np.diag(G))
    L = np.linalg.cholesky(G + 1e-8 * np.eye(M))
    bb = np.linalg.solve(L, c)
    coef, _ = nnls(L.T, bb)
    return coef


class LGBMLatent:
    def __init__(self, k=64, n_estimators=300, learning_rate=0.05, num_leaves=31):
        self.k = k
        self.params = dict(n_estimators=n_estimators, learning_rate=learning_rate,
                           num_leaves=num_leaves, subsample=0.8, colsample_bytree=0.5,
                           n_jobs=-1, verbosity=-1)

    def fit(self, X: np.ndarray, Delta: np.ndarray):
        import lightgbm as lgb
        self.svd = TruncatedSVD(n_components=min(self.k, min(Delta.shape) - 1), random_state=0)
        Z = self.svd.fit_transform(Delta)
        self.models = []
        for j in range(Z.shape[1]):
            m = lgb.LGBMRegressor(**self.params).fit(X, Z[:, j])
            self.models.append(m)
        return self

    def predict(self, X: np.ndarray):
        Zhat = np.column_stack([m.predict(X) for m in self.models])
        return Zhat @ self.svd.components_


class MLPLatent:
    """SVD(Delta) -> torch MLP(standardized X -> whitened latent) -> decode + clip.
    A nonlinear model with a different inductive bias than trees/linear -> ensemble
    diversity. CPU; early-stops on a 10% validation split."""
    def __init__(self, k=128, hidden=512, epochs=150, lr=1e-3, dropout=0.2,
                 batch=512, patience=12, seed=0, n_models=1):
        self.k, self.hidden, self.epochs, self.lr = k, hidden, epochs, lr
        self.dropout, self.batch, self.patience = dropout, batch, patience
        self.seed, self.n_models = seed, n_models

    def _train_one(self, Xtr, Ztr, Xv, Zv, din, dout, seed):
        import torch
        import torch.nn as nn
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(din, self.hidden), nn.ReLU(), nn.Dropout(self.dropout),
            nn.Linear(self.hidden, self.hidden), nn.ReLU(), nn.Dropout(self.dropout),
            nn.Linear(self.hidden, dout))
        opt = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=1e-5)
        lossf = nn.MSELoss()
        best, best_state, bad = 1e9, None, 0
        for _ in range(self.epochs):
            net.train()
            perm = torch.randperm(len(Xtr))
            for s in range(0, len(Xtr), self.batch):
                b = perm[s:s + self.batch]
                opt.zero_grad()
                lossf(net(Xtr[b]), Ztr[b]).backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                vloss = lossf(net(Xv), Zv).item()
            if vloss < best - 1e-5:
                best, bad = vloss, 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state:
            net.load_state_dict(best_state)
        net.eval()
        return net

    def fit(self, X, Delta):
        import torch
        self.svd = TruncatedSVD(n_components=min(self.k, min(Delta.shape) - 1), random_state=0)
        Z = self.svd.fit_transform(Delta)
        self.zmu, self.zsd = Z.mean(0), Z.std(0) + 1e-8
        Zn = ((Z - self.zmu) / self.zsd).astype(np.float32)
        self.xmu = X.mean(0).astype(np.float32)
        self.xsd = X.std(0).astype(np.float32) + 1e-6
        Xs = ((X - self.xmu) / self.xsd).astype(np.float32)
        rng = np.random.default_rng(self.seed)
        idx = rng.permutation(Xs.shape[0])
        nval = max(1, Xs.shape[0] // 10)
        vi, ti = idx[:nval], idx[nval:]
        Xt, Zt = torch.from_numpy(Xs), torch.from_numpy(Zn)
        Xtr, Ztr, Xv, Zv = Xt[ti], Zt[ti], Xt[vi], Zt[vi]
        self.nets = [self._train_one(Xtr, Ztr, Xv, Zv, Xs.shape[1], Zn.shape[1], self.seed + i)
                     for i in range(self.n_models)]    # deep ensemble (multi-seed avg)
        self.dmin, self.dmax = Delta.min(0), Delta.max(0)
        return self

    def predict(self, X):
        import torch
        Xs = ((X - self.xmu) / self.xsd).astype(np.float32)
        Xt = torch.from_numpy(Xs)
        with torch.no_grad():
            Zn_hat = np.mean([net(Xt).numpy() for net in self.nets], axis=0)
        Z = Zn_hat * self.zsd + self.zmu
        return np.clip(Z @ self.svd.components_, self.dmin, self.dmax)


class KNNEmbModel:
    """Cosine-similarity kNN on dense embedding vectors. Finds different neighbors
    than the ECFP-Tanimoto kNN -> a distinct ensemble member for blend diversity."""
    def __init__(self, k=20, power=1.0):
        self.k, self.power = k, power

    def fit(self, emb_train, Delta):
        self.E = emb_train / (np.linalg.norm(emb_train, axis=1, keepdims=True) + 1e-8)
        self.Delta = Delta
        return self

    def predict(self, emb_query):
        Q = emb_query / (np.linalg.norm(emb_query, axis=1, keepdims=True) + 1e-8)
        out = np.zeros((Q.shape[0], self.Delta.shape[1]), dtype=np.float32)
        k = min(self.k, self.E.shape[0])
        for i in range(Q.shape[0]):
            row = Q[i] @ self.E.T                       # cosine sims to all train
            idx = np.argpartition(row, -k)[-k:]
            w = np.clip(row[idx], 0, None) ** self.power
            if w.sum() <= 0:
                continue
            out[i] = (w / w.sum()) @ self.Delta[idx]
        return out


# --------------------------------------------------------------------------- #
# Confidence (for shrinkage)
# --------------------------------------------------------------------------- #
def confidence(query_fps, train_fps, topn=5) -> np.ndarray:
    """Mean of top-N Tanimoto similarities to the training set, in [0,1]."""
    sim = F.tanimoto_matrix(query_fps, train_fps)
    n = min(topn, sim.shape[1])
    part = np.sort(sim, axis=1)[:, -n:]
    return part.mean(axis=1)


# --------------------------------------------------------------------------- #
# Scoring wrapper (exact leaderboard mechanics)
# --------------------------------------------------------------------------- #
def wmse_score(Yhat: np.ndarray, compounds, genes, truth_long, weights=None) -> float:
    """Yhat (n_compound x n_gene) -> mean Mejia-weighted wMSE vs truth_long."""
    pred_long = matrix_to_long(Yhat, compounds, genes, PRED_COL)
    per = score_compounds(truth_long, pred_long, gene_filter=list(genes), weights=weights)
    return aggregate_leaderboards(per)["wmse_mean"]
