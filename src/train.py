"""6-р алхам: сургалт — cross-entropy, padding mask, early stopping.

Хэрэглээ:
    python -m src.train --model cnn_bilstm --features all --esm 35M --tag final
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src import config as C  # noqa: E402
from src.dataio import split_chains  # noqa: E402
from src.dataset import SSDataset, collate  # noqa: E402
from src.metrics import q3  # noqa: E402
from src.models import build_model  # noqa: E402


def get_device(name: str | None = None) -> torch.device:
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def collect_predictions(model: nn.Module, loader: DataLoader, device: torch.device
                        ) -> list[dict]:
    """Гинж бүрээр {id, y_true, y_pred, probs} буцаана (mask хасагдсан)."""
    model.eval()
    out = []
    for batch in loader:
        x = batch["x"].to(device)
        mask = batch["mask"].to(device)
        logits = model(x, mask)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        preds = logits.argmax(-1).cpu().numpy()
        y = batch["y"].numpy()
        for i, cid in enumerate(batch["ids"]):
            keep = y[i] != C.IGNORE_INDEX
            out.append({"id": cid, "y_true": y[i][keep], "y_pred": preds[i][keep],
                        "probs": probs[i][keep]})
    return out


def dataset_q3(preds: list[dict]) -> float:
    y_true = np.concatenate([p["y_true"] for p in preds])
    y_pred = np.concatenate([p["y_pred"] for p in preds])
    return q3(y_true, y_pred)


def class_weights(chains: list[dict], device: torch.device) -> torch.Tensor:
    """Ангийн тэнцвэргүй байдлыг нөхөх урвуу давтамжийн жин."""
    counts = np.array([sum(ch["ss3"].count(s) for ch in chains) for s in C.SS3],
                      dtype=np.float64)
    w = counts.sum() / (len(counts) * np.maximum(counts, 1))
    return torch.tensor(w, dtype=torch.float32, device=device)


def plot_history(history: dict, path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    epochs = range(1, len(history["train_loss"]) + 1)
    ax1.plot(epochs, history["train_loss"], label="train")
    ax1.plot(epochs, history["val_loss"], label="validation")
    ax1.set_xlabel("epoch"); ax1.set_ylabel("cross-entropy алдагдал")
    ax1.set_title("Алдагдлын муруй"); ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(epochs, history["val_q3"], color="tab:green")
    ax2.axhline(0.75, ls="--", c="gray", lw=1, label="шаардлага 0.75")
    ax2.set_xlabel("epoch"); ax2.set_ylabel("Q3 (validation)")
    ax2.set_title("Validation Q3"); ax2.legend(); ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def train_run(model_name: str = "cnn_bilstm", features: str = "all", esm: str = "35M",
              epochs: int = 40, batch_size: int = 16, lr: float = 1e-3,
              weight_decay: float = 1e-4, patience: int = 7, tag: str | None = None,
              use_class_weights: bool = True, max_chains: int | None = None,
              device: str | None = None, verbose: bool = True,
              num_workers: int = 0) -> dict:
    """Нэг загварыг сургаад хамгийн сайн checkpoint-ыг хадгална."""
    tag = tag or f"{model_name}_{features}"
    run_dir = C.RUNS / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    dev = get_device(device)
    torch.manual_seed(C.SEED)

    data = split_chains()
    if max_chains:
        data = {k: v[:max_chains] for k, v in data.items()}

    sets = {k: SSDataset(v, features, esm) for k, v in data.items()}
    loaders = {
        k: DataLoader(ds, batch_size=batch_size, shuffle=(k == "train"),
                      collate_fn=collate, num_workers=num_workers,
                      drop_last=(k == "train" and len(ds) > batch_size))
        for k, ds in sets.items()
    }

    model = build_model(model_name, sets["train"].dim).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    weights = class_weights(data["train"], dev) if use_class_weights else None
    criterion = nn.CrossEntropyLoss(weight=weights, ignore_index=C.IGNORE_INDEX)
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, mode="max", factor=0.5,
                                                       patience=3)

    if verbose:
        print(f"[{tag}] загвар={model_name} шинж={features} хэмжээс={sets['train'].dim} "
              f"параметр={n_params:,} төхөөрөмж={dev}")

    history = {"train_loss": [], "val_loss": [], "val_q3": []}
    best_q3, best_epoch, waited = -1.0, 0, 0
    start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        total, n_batches = 0.0, 0
        for batch in loaders["train"]:
            x, y, mask = batch["x"].to(dev), batch["y"].to(dev), batch["mask"].to(dev)
            logits = model(x, mask)
            loss = criterion(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            total += loss.item()
            n_batches += 1
        train_loss = total / max(n_batches, 1)

        model.eval()
        total, n_batches = 0.0, 0
        with torch.no_grad():
            for batch in loaders["val"]:
                x, y, mask = batch["x"].to(dev), batch["y"].to(dev), batch["mask"].to(dev)
                logits = model(x, mask)
                loss = criterion(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
                total += loss.item()
                n_batches += 1
        val_loss = total / max(n_batches, 1)
        val_q3 = dataset_q3(collect_predictions(model, loaders["val"], dev))

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_q3"].append(val_q3)
        sched.step(val_q3)

        if verbose:
            print(f"  epoch {epoch:3d}  train {train_loss:.4f}  val {val_loss:.4f}  "
                  f"val Q3 {val_q3:.4f}")

        if val_q3 > best_q3:
            best_q3, best_epoch, waited = val_q3, epoch, 0
            torch.save({"state_dict": model.state_dict(), "model": model_name,
                        "features": features, "esm": esm, "dim": sets["train"].dim,
                        "val_q3": val_q3, "epoch": epoch}, run_dir / "best.pt")
        else:
            waited += 1
            if waited >= patience:
                if verbose:
                    print(f"  early stopping (epoch {epoch}, шилдэг {best_epoch})")
                break

    plot_history(history, C.FIGS / f"{tag}_history.png")
    summary = {"tag": tag, "model": model_name, "features": features, "esm": esm,
               "dim": sets["train"].dim, "n_params": n_params,
               "best_val_q3": best_q3, "best_epoch": best_epoch,
               "epochs_run": len(history["train_loss"]),
               "minutes": round((time.time() - start) / 60, 2)}
    (run_dir / "history.json").write_text(json.dumps({**summary, "history": history},
                                                     indent=1))
    if verbose:
        print(f"[{tag}] шилдэг val Q3 = {best_q3:.4f} (epoch {best_epoch}), "
              f"{summary['minutes']} мин -> {run_dir/'best.pt'}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cnn_bilstm",
                    choices=["mlp", "cnn", "cnn_bilstm", "cnn_transformer"])
    ap.add_argument("--features", default="all",
                    choices=["onehot", "physchem", "esm", "onehot+physchem",
                             "onehot+esm", "physchem+esm", "all"])
    ap.add_argument("--esm", default="35M", choices=list(C.ESM_MODELS))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=7)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--no-class-weights", action="store_true")
    ap.add_argument("--max-chains", type=int, default=None, help="хурдан тест")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    train_run(model_name=args.model, features=args.features, esm=args.esm,
              epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
              patience=args.patience, tag=args.tag,
              use_class_weights=not args.no_class_weights,
              max_chains=args.max_chains, device=args.device)


if __name__ == "__main__":
    main()
