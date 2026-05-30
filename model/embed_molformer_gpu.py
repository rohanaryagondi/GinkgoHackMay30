"""Self-contained MolFormer-XL embedding precompute (env-tahoex1, transformers 4.46).

Reproduces embed.py's cache filename + mean-pooling EXACTLY so the CPU `vcpi`
pipeline (transformers 5.9, where MoLFormer fails to load) just loads the cache
when run with --molformer. No pandas/config dependency -> runs in env-tahoex1.

Usage: python embed_molformer_gpu.py <train_smiles.txt> <test_smiles.txt> [cpu|cuda]
"""
import os, sys, hashlib
import numpy as np

ART = "/home/rag88/scratch_pi_mg269/rag88/vcpi-contest/artifacts"
os.environ.setdefault("HF_HOME", "/home/rag88/scratch_pi_mg269/rag88/vcpi-contest/cache/hf")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
MODEL = "ibm/MoLFormer-XL-both-10pct"


def _key(model, smiles):
    return hashlib.sha256((model + "\n" + "\n".join(smiles)).encode()).hexdigest()[:16]


def embed(smiles, tag, device, bs=64, max_len=128):
    import torch
    from transformers import AutoModel, AutoTokenizer
    smiles = [str(s) for s in smiles]
    cpath = os.path.join(ART, f"emb_{tag}_{MODEL.split('/')[-1]}_{_key(MODEL, smiles)}.npy")
    if os.path.exists(cpath):
        print(f"[skip] exists: {cpath}", flush=True)
        return
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    model = AutoModel.from_pretrained(MODEL, trust_remote_code=True,
                                      deterministic_eval=True).eval().to(device)
    outs = []
    with torch.no_grad():
        for i in range(0, len(smiles), bs):
            b = smiles[i:i + bs]
            enc = tok(b, return_tensors="pt", padding=True, truncation=True,
                      max_length=max_len).to(device)
            hs = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).type_as(hs)
            pooled = (hs * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
            outs.append(pooled.cpu().numpy().astype(np.float32))
            if i % (bs * 20) == 0:
                print(f"  {tag}: {i+len(b)}/{len(smiles)}", flush=True)
    emb = np.vstack(outs)
    np.save(cpath, emb)
    print(f"[saved] {cpath}  shape={emb.shape}", flush=True)


def _read(path):
    with open(path) as f:
        txt = f.read()
    lines = txt.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    return lines


if __name__ == "__main__":
    tr = _read(sys.argv[1])
    te = _read(sys.argv[2])
    device = sys.argv[3] if len(sys.argv) > 3 else "cuda"
    import torch
    if device == "cuda" and not torch.cuda.is_available():
        print("[warn] cuda requested but unavailable -> cpu", flush=True)
        device = "cpu"
    print(f"device={device}  train={len(tr)}  test={len(te)}", flush=True)
    embed(tr, "real_train", device)
    embed(te, "real_test", device)
    print("DONE", flush=True)
