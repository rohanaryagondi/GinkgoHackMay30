"""Low-memory VCPI training-data loader (peak RAM ~3 GB).

Instead of loading whole wide parquets into RAM and building a float64 CPM
matrix over all 78k genes (the ~30+ GB approach), we:
  1. STREAM each release's parquet to disk (no RAM),
  2. read only the THP-1/24h/10uM sample columns, in CHUNKS (lazy projection),
  3. compute log2(CPM+1) ONLY for the 12,995 scored genes -- library size is
     still summed over ALL genes, so results are numerically identical to the
     canonical counts_to_expression() restricted to the scored set,
  4. accumulate per-compound means on the fly.

Output: Y (n_compound x 12,995) float32 + compound/gene/chemistry sidecars.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

import config


def _stream(url, dest, chunk=1 << 22):
    import requests
    with requests.get(url, stream=True, timeout=(60, None)) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for c in r.iter_content(chunk):
                if c:
                    f.write(c)


def _filter_meta(meta: pd.DataFrame, drop_controls: bool) -> pd.DataFrame:
    m = meta[
        (meta["cell_line"] == config.CELL_LINE)
        & (meta["timepoint"] == config.TIMEPOINT)
        & (
            ((meta["compound_concentration"] == 10_000)
             & (meta["compound_concentration_unit"] == "nM"))
            | (meta["user_compound_id"] == "DMSO")
        )
    ].copy()
    if drop_controls and "is_control" in m.columns:
        m = m[~m["is_control"].astype(bool)]
    return m


def expr_from_counts_df(counts: pd.DataFrame, s2c: dict, genes: list[str]) -> pd.DataFrame:
    """In-memory reference: counts (gene_id index x sample cols) -> per-compound
    mean log2(CPM+1) on `genes`. Library size from ALL genes in `counts`.
    Used by the unit test; the streaming path below mirrors this math.
    """
    lib = counts.to_numpy(dtype=np.float64).sum(axis=0)            # per sample, all genes
    sub = counts.reindex(genes)                                    # scored genes (NaN if absent)
    arr = sub.to_numpy(dtype=np.float64)
    arr = np.where(np.isnan(arr), 0.0, arr)
    safe = np.where(lib == 0, np.nan, lib)
    logcpm = np.log2(arr / safe[None, :] * 1e6 + 1.0)              # (genes, samples)
    out = {}
    cnt = {}
    for j, sid in enumerate(counts.columns.astype(str)):
        comp = s2c.get(sid)
        if comp is None or np.isnan(logcpm[:, j]).any():
            continue
        out.setdefault(comp, np.zeros(len(genes)))
        out[comp] += logcpm[:, j]
        cnt[comp] = cnt.get(comp, 0) + 1
    comps = sorted(out)
    Y = np.vstack([out[c] / cnt[c] for c in comps])
    return pd.DataFrame(Y, index=comps, columns=genes)


def download_and_build(jobs=None, out=None, drop_controls=True, col_chunk=2000,
                       save=True):
    """Stream + low-mem build. Returns (Y, smiles, compounds, genes)."""
    import polars as pl
    import vcpi
    from vcpi.data import resolve_dataset_url   # not re-exported at package top level

    jobs = jobs or config.CONTEST_JOBS
    out = Path(out or config.DATA)
    os.environ.setdefault("TVC_TOKEN", config.load_token() or "")
    genes = config.gene_filter()
    G = len(genes)
    gidx = {g: i for i, g in enumerate(genes)}

    sums: dict[str, np.ndarray] = {}
    ns: dict[str, int] = {}
    metas, chems = [], []

    for job in jobs:
        url = resolve_dataset_url(job)
        raw = out / f"_raw_{job}.parquet"
        print(f"[{job}] streaming parquet to disk...", flush=True)
        _stream(url, raw)
        meta = vcpi.load_metadata(job).to_pandas()
        all_ids = set(meta["sequenced_id"].astype(str))
        m = _filter_meta(meta, drop_controls)
        s2c = dict(zip(m["sequenced_id"].astype(str), m["user_compound_id"].astype(str)))

        cols = pl.scan_parquet(raw).collect_schema().names()
        gene_cands = [c for c in cols if c not in all_ids]
        if len(gene_cands) != 1:
            raise ValueError(f"{job}: expected 1 gene-id column, got {gene_cands[:5]}")
        gcol = gene_cands[0]
        keep = [c for c in m["sequenced_id"].astype(str).tolist() if c in cols]

        gene_ids = pl.scan_parquet(raw).select(gcol).collect()[gcol].to_list()
        rows = np.array([i for i, g in enumerate(gene_ids) if g in gidx])
        pos = np.array([gidx[gene_ids[i]] for i in rows])
        print(f"[{job}] {len(keep)} samples; {len(rows)}/{len(gene_ids)} scored genes present",
              flush=True)

        for s in range(0, len(keep), col_chunk):
            chunk = keep[s:s + col_chunk]
            arr = pl.scan_parquet(raw).select(chunk).collect().to_numpy()   # (genes, chunk)
            lib = arr.sum(axis=0).astype(np.float64)
            sc = arr[rows, :].astype(np.float64)
            safe = np.where(lib == 0, np.nan, lib)
            logcpm = np.log2(sc / safe[None, :] * 1e6 + 1.0).astype(np.float32)
            for j, sid in enumerate(chunk):
                comp = s2c.get(sid)
                if comp is None:
                    continue
                col = logcpm[:, j]
                if np.isnan(col).any():            # zero-library sample
                    continue
                if comp not in sums:
                    sums[comp] = np.zeros(G, dtype=np.float64)
                    ns[comp] = 0
                sums[comp][pos] += col
                ns[comp] += 1
            del arr, sc, logcpm
        metas.append(m)
        chems.append(vcpi.load_chem(job).to_pandas())
        os.remove(raw)

    comps = sorted([c for c in sums if ns[c] > 0])
    Y = np.vstack([sums[c] / ns[c] for c in comps]).astype(np.float32)
    metadata = pd.concat(metas, ignore_index=True)
    chemistry = pd.concat(chems, ignore_index=True).drop_duplicates("user_compound_id")

    if save:
        np.save(out / "Y.npy", Y)
        pd.Series(comps, name="compound").to_csv(out / "Y_compounds.csv", index=False)
        pd.Series(genes, name="gene_id").to_csv(out / "Y_genes.csv", index=False)
        metadata.to_parquet(out / "train_metadata.parquet")
        chemistry.to_parquet(out / "train_chemistry.parquet")
        print(f"saved Y {Y.shape} + sidecars to {out}", flush=True)

    return _attach_smiles(Y, comps, genes, chemistry)


def _attach_smiles(Y, comps, genes, chemistry):
    smap = dict(zip(chemistry["user_compound_id"].astype(str), chemistry["smiles"].astype(str)))
    keep = [i for i, c in enumerate(comps)
            if c in smap and isinstance(smap[c], str) and smap[c] not in ("", "None", "nan")]
    Y = Y[keep]
    comps = [comps[i] for i in keep]
    smiles = [smap[c] for c in comps]
    print(f"Y={Y.shape} compounds_with_smiles={len(comps)} genes={len(genes)}", flush=True)
    return Y, smiles, comps, genes


def load_cached():
    Y = np.load(config.DATA / "Y.npy")
    comps = pd.read_csv(config.DATA / "Y_compounds.csv")["compound"].astype(str).tolist()
    genes = pd.read_csv(config.DATA / "Y_genes.csv")["gene_id"].astype(str).tolist()
    chemistry = pd.read_parquet(config.DATA / "train_chemistry.parquet")
    return _attach_smiles(Y, comps, genes, chemistry)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "download":
        download_and_build()
    else:
        load_cached()
