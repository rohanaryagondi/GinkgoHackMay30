"""Central config + canonical asset loaders for the VCPI Drug-seq contest.

Fixed context: THP-1, 24h, 10 uM. Task = predict per-(compound,gene) mean
log2(CPM+1) for held-out compounds. Metric = Mejia per-(gene,compound)
weighted MSE (lower better; per-gene-mean baseline ~0.507).
"""
from __future__ import annotations

import os
from pathlib import Path

PROJ = Path("/home/rag88/scratch_pi_mg269/rag88/vcpi-contest")
DATA = PROJ / "data"
ARTIFACTS = PROJ / "artifacts"
CACHE = PROJ / "cache"
LOGS = PROJ / "logs"
for _d in (DATA, ARTIFACTS, CACHE, LOGS):
    _d.mkdir(parents=True, exist_ok=True)

# Contest condition (everything in train/test is held at these values).
CELL_LINE = "THP-1"
TIMEPOINT = "24h"
CONC_UM = 10.0
CONTEST_JOBS = ["tvc-bhr-009", "tvc-kdl-010", "tvc-qnu-012"]

# Control wells documented in the README (user_compound_id values).
CONTROL_IDS = ["DMSO", "Staurosporine", "Brefeldin A", "Rigosertib", "Trichostatin A"]


def load_token() -> str | None:
    """Read TVC_TOKEN from env or the gitignored secrets file."""
    tok = os.environ.get("TVC_TOKEN")
    if tok:
        return tok
    f = PROJ / "secrets" / "tvc.env"
    if f.exists():
        for line in f.read_text().splitlines():
            if "TVC_TOKEN" in line and "=" in line:
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def gene_filter() -> list[str]:
    """The 12,995 scored Ensembl gene IDs (sorted), from the contest wheel."""
    from vcpi_prediction_contest import load_gene_filter
    return load_gene_filter()


def test_compounds():
    """Bundled held-out test compounds (1,064 rows; compound as str)."""
    from vcpi_prediction_contest import load_test_compounds
    return load_test_compounds()


def weights_matrix(path: str | os.PathLike | None = None):
    """Mejia per-(gene,compound) weight matrix (genes x train_compounds).

    Columns are training user_compound_id strings; usable for CV scoring of
    held-out *training* compounds, exactly like the leaderboard.
    """
    from vcpi_prediction_contest import load_weights_matrix
    # Prefer a local copy if we cached one to avoid re-downloading 365 MB.
    local = DATA / "weights.parquet"
    if path is None and local.exists():
        os.environ.setdefault("VCPI_WEIGHTS_PATH", str(local))
    return load_weights_matrix(path)
