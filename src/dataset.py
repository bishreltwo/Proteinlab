"""PyTorch Dataset ба padding-тай collate."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from src import config as C
from src.features import build_features, feature_dim, labels


class SSDataset(Dataset):
    def __init__(self, chains: list[dict], feature_set: str, esm_key: str,
                 cache: bool = False):
        self.chains = chains
        self.feature_set = feature_set
        self.esm_key = esm_key
        self.dim = feature_dim(feature_set, esm_key)
        self._cache: dict[int, np.ndarray] = {} if cache else None

    def __len__(self) -> int:
        return len(self.chains)

    def __getitem__(self, i: int):
        chain = self.chains[i]
        if self._cache is not None and i in self._cache:
            x = self._cache[i]
        else:
            x = build_features(chain, self.feature_set, self.esm_key)
            if self._cache is not None:
                self._cache[i] = x
        return {
            "x": torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)),
            "y": torch.from_numpy(labels(chain["ss3"])),
            "id": chain["id"],
        }


def collate(batch: list[dict]) -> dict:
    """Урт нь ялгаатай гинжүүдийг тэглэж (pad) нэг тензор болгоно."""
    lengths = [b["x"].shape[0] for b in batch]
    B, L, D = len(batch), max(lengths), batch[0]["x"].shape[1]

    x = torch.zeros(B, L, D)
    y = torch.full((B, L), C.IGNORE_INDEX, dtype=torch.long)
    mask = torch.zeros(B, L, dtype=torch.bool)      # True = жинхэнэ үлдэгдэл

    for i, b in enumerate(batch):
        n = lengths[i]
        x[i, :n] = b["x"]
        y[i, :n] = b["y"]
        mask[i, :n] = True
    return {"x": x, "y": y, "mask": mask, "ids": [b["id"] for b in batch]}
