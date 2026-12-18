"""4-р алхам: шинж тэмдгүүд — one-hot, физик-химийн, ESM-2 эмбеддинг.

ESM-2 эмбеддингийг нэг удаа тооцоод дискэнд (float16) хадгална:
    data/embeddings/<model>/<chain id>.npy

Хэрэглээ:
    python -m src.features --esm 35M            # эмбеддинг урьдчилан тооцох
"""
from __future__ import annotations

import argparse

import numpy as np

from src import config as C

# ------------------------------------------------- физик-химийн хүснэгт (z-score)
_PC_RAW = np.array([C.PHYSCHEM[a] for a in C.AA], dtype=np.float32)
_PC_Z = (_PC_RAW - _PC_RAW.mean(0)) / (_PC_RAW.std(0) + 1e-8)
# Мэдэгдэхгүй үлдэгдэл (X) -> дундаж = 0 вектор
_PC_TABLE = np.vstack([_PC_Z, np.zeros((1, C.N_PHYSCHEM), dtype=np.float32)])


def seq_indices(seq: str) -> np.ndarray:
    return np.array([C.AA_IDX.get(a, C.UNK_IDX) for a in seq], dtype=np.int64)


def onehot(seq: str) -> np.ndarray:
    """(L, 21) one-hot матриц."""
    idx = seq_indices(seq)
    out = np.zeros((len(seq), C.N_AA), dtype=np.float32)
    out[np.arange(len(seq)), idx] = 1.0
    return out


def physchem(seq: str) -> np.ndarray:
    """(L, 8) нормчилсон физик-химийн шинж."""
    return _PC_TABLE[seq_indices(seq)]


def labels(ss3: str) -> np.ndarray:
    """(L,) ангиллын индекс; оноолтгүй үлдэгдэл -> IGNORE_INDEX."""
    return np.array([C.SS3_IDX.get(s, C.IGNORE_INDEX) for s in ss3], dtype=np.int64)


# --------------------------------------------------------------- ESM-2 эмбеддинг
def embedding_path(chain_id: str, esm_key: str):
    return C.EMBED / esm_key / f"{chain_id}.npy"


def load_embedding(chain_id: str, esm_key: str) -> np.ndarray:
    path = embedding_path(chain_id, esm_key)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} алга. Эхлээд: python -m src.features --esm {esm_key}")
    return np.load(path).astype(np.float32)


FEATURE_SETS = {
    "onehot": ("onehot",),
    "physchem": ("physchem",),
    "esm": ("esm",),
    "onehot+physchem": ("onehot", "physchem"),
    "onehot+esm": ("onehot", "esm"),
    "physchem+esm": ("physchem", "esm"),
    "all": ("onehot", "physchem", "esm"),
}


def feature_dim(feature_set: str, esm_key: str) -> int:
    parts = FEATURE_SETS[feature_set]
    dim = 0
    dim += C.N_AA if "onehot" in parts else 0
    dim += C.N_PHYSCHEM if "physchem" in parts else 0
    dim += C.ESM_DIM[esm_key] if "esm" in parts else 0
    return dim


def build_features(chain: dict, feature_set: str, esm_key: str) -> np.ndarray:
    """(L, D) шинжийн матриц угсарна."""
    parts = FEATURE_SETS[feature_set]
    blocks = []
    if "onehot" in parts:
        blocks.append(onehot(chain["seq"]))
    if "physchem" in parts:
        blocks.append(physchem(chain["seq"]))
    if "esm" in parts:
        emb = load_embedding(chain["id"], esm_key)
        if len(emb) != len(chain["seq"]):
            raise ValueError(f"{chain['id']}: эмбеддингийн урт таарахгүй байна")
        blocks.append(emb)
    return np.concatenate(blocks, axis=1) if len(blocks) > 1 else blocks[0]


# ---------------------------------------------------------- урьдчилан тооцох
_ESM_CACHE: dict[str, tuple] = {}


def get_esm(esm_key: str, device: str | None = None):
    """ESM-2 загвар ба tokenizer-ийг нэг удаа ачаалж санах ойд хадгална."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    key = f"{esm_key}:{device}"
    if key not in _ESM_CACHE:
        name = C.ESM_MODELS[esm_key]
        print(f"ESM-2 ачаалж байна: {name} ({device})")
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModel.from_pretrained(name).to(device).eval()
        _ESM_CACHE[key] = (tok, model, device)
    return _ESM_CACHE[key]


def embed_sequences(seqs: list[str], esm_key: str, device: str | None = None
                    ) -> list[np.ndarray]:
    """Дараалал бүрт (L, D) эмбеддинг (BOS/EOS токен хасагдсан)."""
    import torch

    tok, model, dev = get_esm(esm_key, device)
    enc = tok(seqs, return_tensors="pt", padding=True)
    enc = {k: v.to(dev) for k, v in enc.items()}
    with torch.no_grad():
        hidden = model(**enc).last_hidden_state
    return [hidden[i, 1:len(s) + 1].float().cpu().numpy() for i, s in enumerate(seqs)]


def precompute(esm_key: str, batch_tokens: int = 8000, device: str | None = None) -> None:
    import torch
    from tqdm import tqdm

    from src.dataio import load_chains

    tok, model, device = get_esm(esm_key, device)
    out_dir = C.EMBED / esm_key
    out_dir.mkdir(parents=True, exist_ok=True)

    todo = [ch for ch in load_chains() if not embedding_path(ch["id"], esm_key).exists()]
    todo.sort(key=lambda c: len(c["seq"]))
    print(f"Тооцох гинж: {len(todo)}")

    batch: list[dict] = []
    def flush():
        if not batch:
            return
        enc = tok([c["seq"] for c in batch], return_tensors="pt", padding=True)
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            hidden = model(**enc).last_hidden_state   # (B, 1+L+1, D)
        for i, ch in enumerate(batch):
            L = len(ch["seq"])
            vec = hidden[i, 1:L + 1].to(torch.float16).cpu().numpy()
            np.save(embedding_path(ch["id"], esm_key), vec)
        batch.clear()

    for ch in tqdm(todo, desc=f"esm-{esm_key}", unit="chain"):
        batch.append(ch)
        if len(batch) * len(batch[-1]["seq"]) > batch_tokens:
            flush()
    flush()
    print(f"-> {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--esm", default="35M", choices=list(C.ESM_MODELS))
    ap.add_argument("--batch-tokens", type=int, default=8000)
    args = ap.parse_args()
    precompute(args.esm, args.batch_tokens)


if __name__ == "__main__":
    main()
