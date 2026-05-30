"""Molecular featurization for compound -> expression modeling.

Produces, for a list of SMILES:
  - ECFP4 + ECFP6 Morgan bit fingerprints (for ML + Tanimoto kNN)
  - RDKit 2D physicochemical descriptors (cleaned, finite)
  - RDKit ExplicitBitVect objects (for fast BulkTanimotoSimilarity)

Caches results to artifacts/ keyed by a hash of the SMILES list.
"""
from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem import rdFingerprintGenerator as fpg
from rdkit.ML.Descriptors.MoleculeDescriptors import MolecularDescriptorCalculator

RDLogger.DisableLog("rdApp.*")

_DESC_NAMES = [n for n, _ in Descriptors._descList]
_DESC_CALC = MolecularDescriptorCalculator(_DESC_NAMES)
_ECFP4 = fpg.GetMorganGenerator(radius=2, fpSize=2048)
_ECFP6 = fpg.GetMorganGenerator(radius=3, fpSize=2048)


def _mol(smiles: str):
    if not smiles or not isinstance(smiles, str):
        return None
    return Chem.MolFromSmiles(smiles)


def fp_objects(smiles_list, radius: int = 2, nbits: int = 2048):
    """RDKit ExplicitBitVects (None for invalid SMILES) for Tanimoto kNN."""
    gen = fpg.GetMorganGenerator(radius=radius, fpSize=nbits)
    out = []
    for s in smiles_list:
        m = _mol(s)
        out.append(gen.GetFingerprint(m) if m is not None else None)
    return out


def tanimoto_matrix(query_fps, ref_fps) -> np.ndarray:
    """(n_query x n_ref) Tanimoto similarity; rows/cols with None fp -> 0."""
    n_q, n_r = len(query_fps), len(ref_fps)
    sim = np.zeros((n_q, n_r), dtype=np.float32)
    ref_valid = [(j, fp) for j, fp in enumerate(ref_fps) if fp is not None]
    ref_idx = [j for j, _ in ref_valid]
    ref_objs = [fp for _, fp in ref_valid]
    if not ref_objs:
        return sim
    for i, q in enumerate(query_fps):
        if q is None:
            continue
        s = DataStructs.BulkTanimotoSimilarity(q, ref_objs)
        sim[i, ref_idx] = np.asarray(s, dtype=np.float32)
    return sim


def _bits(gen, mol, nbits) -> np.ndarray:
    arr = np.zeros(nbits, dtype=np.uint8)
    if mol is not None:
        DataStructs.ConvertToNumpyArray(gen.GetFingerprint(mol), arr)
    return arr


def _descriptors(mol) -> np.ndarray:
    if mol is None:
        return np.full(len(_DESC_NAMES), np.nan, dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        vals = _DESC_CALC.CalcDescriptors(mol)
    return np.asarray(vals, dtype=np.float64)


def _key(smiles_list) -> str:
    h = hashlib.sha256("\n".join(smiles_list).encode()).hexdigest()[:16]
    return h


def featurize(smiles_list, cache_dir: Path | None = None, tag: str = "") -> dict:
    """Featurize SMILES -> {ecfp4, ecfp6, desc, desc_names, valid, smiles}.

    desc is NaN/inf-cleaned (column medians imputed; constant cols kept).
    Cached to cache_dir/feat_<tag>_<hash>.npz.
    """
    smiles_list = [str(s) for s in smiles_list]
    cache_dir = Path(cache_dir) if cache_dir else Path(".")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cpath = cache_dir / f"feat_{tag}_{_key(smiles_list)}.npz"
    if cpath.exists():
        d = np.load(cpath, allow_pickle=True)
        return {
            "ecfp4": d["ecfp4"], "ecfp6": d["ecfp6"], "desc": d["desc"],
            "desc_names": list(d["desc_names"]), "valid": d["valid"],
            "smiles": list(d["smiles"]),
        }

    mols = [_mol(s) for s in smiles_list]
    valid = np.array([m is not None for m in mols], dtype=bool)
    ecfp4 = np.stack([_bits(_ECFP4, m, 2048) for m in mols])
    ecfp6 = np.stack([_bits(_ECFP6, m, 2048) for m in mols])
    desc = np.stack([_descriptors(m) for m in mols])

    # Clean descriptors: inf -> nan, then impute column medians over valid rows.
    desc[~np.isfinite(desc)] = np.nan
    med = np.nanmedian(np.where(valid[:, None], desc, np.nan), axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    inds = np.where(np.isnan(desc))
    desc[inds] = np.take(med, inds[1])

    np.savez_compressed(
        cpath, ecfp4=ecfp4, ecfp6=ecfp6, desc=desc,
        desc_names=np.array(_DESC_NAMES), valid=valid,
        smiles=np.array(smiles_list, dtype=object),
    )
    return {
        "ecfp4": ecfp4, "ecfp6": ecfp6, "desc": desc,
        "desc_names": _DESC_NAMES, "valid": valid, "smiles": smiles_list,
    }


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    import config
    tc = config.test_compounds()
    smi = tc["smiles"].tolist()
    feat = featurize(smi, cache_dir=config.ARTIFACTS, tag="test")
    print(f"test compounds: {len(smi)}  valid mols: {feat['valid'].sum()}")
    print(f"ecfp4: {feat['ecfp4'].shape}  ecfp6: {feat['ecfp6'].shape}  desc: {feat['desc'].shape}")
    print(f"n descriptors: {len(feat['desc_names'])}; finite desc: {np.isfinite(feat['desc']).all()}")
    print(f"mean ECFP4 bits set: {feat['ecfp4'].sum(1).mean():.1f}")
