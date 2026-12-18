"""7-р алхам: тест олонлог дээрх үнэлгээ.

Q3, анги бүрийн precision/recall/F1, confusion matrix (зураг), SOV, мөн
1-2 жишээ уураг дээр таамаглалыг DSSP-тэй зэрэгцүүлэн харуулна.

Хэрэглээ:
    python -m src.evaluate --tag final --examples 2
"""
from __future__ import annotations

import argparse
import json

import matplotlib
import numpy as np
import torch
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src import config as C  # noqa: E402
from src.dataio import split_chains  # noqa: E402
from src.dataset import SSDataset, collate  # noqa: E402
from src.metrics import (confusion, format_confusion, per_class, q3,  # noqa: E402
                         sov_dataset)
from src.models import build_model  # noqa: E402
from src.train import collect_predictions, get_device  # noqa: E402


def load_checkpoint(tag: str, device: torch.device):
    path = C.RUNS / tag / "best.pt"
    if not path.exists():
        raise FileNotFoundError(f"{path} алга. Эхлээд src.train-г ажиллуул.")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["model"], ckpt["dim"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def plot_confusion(m: np.ndarray, path, title: str) -> None:
    norm = m / np.maximum(m.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(C.SS3)), list(C.SS3))
    ax.set_yticks(range(len(C.SS3)), list(C.SS3))
    ax.set_xlabel("Таамаглал"); ax.set_ylabel("Жинхэнэ (DSSP)")
    ax.set_title(title)
    for i in range(len(C.SS3)):
        for j in range(len(C.SS3)):
            ax.text(j, i, f"{norm[i, j]:.2f}\n{m[i, j]}", ha="center", va="center",
                    fontsize=9, color="white" if norm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def show_example(chain: dict, pred: dict, width: int = 60) -> str:
    """Дараалал / DSSP / таамаглалыг мөр мөрөөр зэрэгцүүлэн харуулна."""
    seq = chain["seq"]
    keep = [i for i, s in enumerate(chain["ss3"]) if s in C.SS3_IDX]
    true_s = "".join(C.SS3[i] for i in pred["y_true"])
    pred_s = "".join(C.SS3[i] for i in pred["y_pred"])
    seq_s = "".join(seq[i] for i in keep)
    match = "".join("." if a == b else "x" for a, b in zip(true_s, pred_s))

    lines = [f"{chain['id']}  урт={len(seq_s)}  Q3={q3(pred['y_true'], pred['y_pred']):.3f}"]
    for start in range(0, len(seq_s), width):
        end = start + width
        lines += [
            f"  {start + 1:>4}  SEQ  {seq_s[start:end]}",
            f"        DSSP {true_s[start:end]}",
            f"        PRED {pred_s[start:end]}",
            f"        DIFF {match[start:end]}",
            "",
        ]
    return "\n".join(lines)


def evaluate(tag: str, split: str = "test", examples: int = 2, batch_size: int = 16,
             device: str | None = None, verbose: bool = True) -> dict:
    dev = get_device(device)
    model, ckpt = load_checkpoint(tag, dev)

    chains = split_chains()[split]
    by_id = {ch["id"]: ch for ch in chains}
    ds = SSDataset(chains, ckpt["features"], ckpt["esm"])
    loader = DataLoader(ds, batch_size=batch_size, collate_fn=collate)
    preds = collect_predictions(model, loader, dev)

    y_true = np.concatenate([p["y_true"] for p in preds])
    y_pred = np.concatenate([p["y_pred"] for p in preds])

    m = confusion(y_true, y_pred)
    results = {
        "tag": tag, "split": split, "model": ckpt["model"],
        "features": ckpt["features"], "esm": ckpt["esm"], "dim": ckpt["dim"],
        "n_chains": len(preds), "n_residues": int(len(y_true)),
        "q3": q3(y_true, y_pred),
        "per_class": per_class(y_true, y_pred),
        "sov": sov_dataset([(p["y_true"], p["y_pred"]) for p in preds]),
        "confusion": m.tolist(),
    }

    out_dir = C.RUNS / tag
    (out_dir / f"eval_{split}.json").write_text(json.dumps(results, indent=1))
    fig_path = C.FIGS / f"{tag}_confusion_{split}.png"
    plot_confusion(m, fig_path, f"{tag} — {split} (Q3={results['q3']:.3f})")

    if verbose:
        print(f"\n=== {tag} / {split}: {len(preds)} гинж, {len(y_true):,} үлдэгдэл ===")
        print(f"Q3 = {results['q3']:.4f}   (шаардлага >= 0.75)")
        print(f"SOV = {results['sov']['overall']:.1f}  "
              + "  ".join(f"SOV_{s}={results['sov'][s]:.1f}" for s in C.SS3))
        print("\nАнги бүрээр:")
        print(f"  {'анги':<6}{'precision':>11}{'recall':>9}{'F1':>8}{'дэмжлэг':>10}")
        for name, s in results["per_class"].items():
            print(f"  {name:<6}{s['precision']:>11.3f}{s['recall']:>9.3f}"
                  f"{s['f1']:>8.3f}{s['support']:>10d}")
        print("\nConfusion matrix (мөр = жинхэнэ, багана = таамаглал):")
        print(format_confusion(m))
        print(f"\nЗураг: {fig_path}")

        if examples:
            # Хамгийн сайн ба хамгийн муу жишээг харуулбал шинжилгээ ойлгомжтой.
            ranked = sorted(preds, key=lambda p: q3(p["y_true"], p["y_pred"]))
            picks = [ranked[-1]] + ranked[:examples - 1] if examples > 1 else [ranked[-1]]
            print("\n=== Жишээ уураг: таамаглал vs DSSP ===")
            for p in picks:
                print(show_example(by_id[p["id"]], p))
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="final")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--examples", type=int, default=2)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    evaluate(args.tag, args.split, args.examples, device=args.device)


if __name__ == "__main__":
    main()
