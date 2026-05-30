"""Chemical language-model embeddings for SMILES (ChemBERTa / MoLFormer).

Mean-pools the final hidden states (attention-masked) into a fixed vector per
molecule. Cached to artifacts. HF cache is redirected to scratch to avoid the
home quota. CPU by default (this node has no GPU); pass device='cuda' on SLURM.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

import config

os.environ.setdefault("HF_HOME", str(config.CACHE / "hf"))
os.environ.setdefault("TRANSFORMERS_OFFLINE", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Reliable default + optional stronger model.
DEFAULT_MODELS = ["DeepChem/ChemBERTa-77M-MLM"]
MOLFORMER = "ibm/MoLFormer-XL-both-10pct"


def _key(model, smiles_list):
    h = hashlib.sha256((model + "\n" + "\n".join(smiles_list)).encode()).hexdigest()[:16]
    return h


def embed_one(smiles_list, model_name, batch_size=64, device="cpu",
              cache_dir=None, tag="", max_len=128):
    """Mean-pooled embeddings (n x d) for one model, cached."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    smiles_list = [str(s) for s in smiles_list]
    cache_dir = Path(cache_dir or config.ARTIFACTS)
    cpath = cache_dir / f"emb_{tag}_{model_name.split('/')[-1]}_{_key(model_name, smiles_list)}.npy"
    if cpath.exists():
        return np.load(cpath)

    trust = "MoLFormer" in model_name or "MoLFormer".lower() in model_name.lower()
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust)
    model = AutoModel.from_pretrained(model_name, trust_remote_code=trust,
                                      deterministic_eval=True) if trust else \
            AutoModel.from_pretrained(model_name)
    model.eval().to(device)

    outs = []
    with torch.no_grad():
        for i in range(0, len(smiles_list), batch_size):
            batch = smiles_list[i:i + batch_size]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True,
                      max_length=max_len).to(device)
            hs = model(**enc).last_hidden_state            # (b, t, d)
            mask = enc["attention_mask"].unsqueeze(-1).type_as(hs)
            pooled = (hs * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
            outs.append(pooled.cpu().numpy().astype(np.float32))
    emb = np.vstack(outs)
    np.save(cpath, emb)
    return emb


def embed_smiles(smiles_list, models=None, include_molformer=False, device="cpu",
                 cache_dir=None, tag=""):
    """Concatenate embeddings from one or more models -> (n x D)."""
    models = list(models or DEFAULT_MODELS)
    if include_molformer and MOLFORMER not in models:
        models.append(MOLFORMER)
    mats, used = [], []
    for m in models:
        try:
            e = embed_one(smiles_list, m, device=device, cache_dir=cache_dir, tag=tag)
            mats.append(e)
            used.append((m, e.shape[1]))
        except Exception as exc:  # a model that won't load shouldn't kill the run
            print(f"  [embed] skipping {m}: {type(exc).__name__}: {str(exc)[:120]}")
    if not mats:
        raise RuntimeError("no embedding model loaded")
    print(f"  [embed] used: {used}")
    return np.hstack(mats)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    tc = config.test_compounds()
    emb = embed_smiles(tc["smiles"].tolist()[:32], tag="smoketest")
    print("embedding shape (32 compounds):", emb.shape)
