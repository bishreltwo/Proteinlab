"""8-р алхам: шинэ дараалал дээр хоёрдогч бүтэц таамаглах программ.

Хэрэглээ:
    python predict.py --seq MKTAYIAKQRQISFVKSHFSRQ...
    python predict.py --fasta my.fasta --tag final --tsv out.tsv

Гаралт: үлдэгдэл бүрийн ангилал (H/E/C) ба магадлал.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from src import config as C
from src.evaluate import load_checkpoint
from src.features import FEATURE_SETS, embed_sequences, onehot, physchem
from src.train import get_device


def read_fasta(path: Path) -> list[tuple[str, str]]:
    records, name, buf = [], None, []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith(">"):
            if name is not None:
                records.append((name, "".join(buf)))
            name, buf = line[1:].split()[0] or f"seq_{len(records) + 1}", []
        elif line:
            buf.append(line)
    if name is not None:
        records.append((name, "".join(buf)))
    return records


def clean(seq: str) -> str:
    """Том үсэг болгож, стандарт бус үсгийг X болгоно."""
    seq = "".join(seq.split()).upper()
    return "".join(a if a in C.AA_IDX else "X" for a in seq)


def build_input(seqs: list[str], feature_set: str, esm_key: str,
                device: str | None = None) -> list[np.ndarray]:
    """Диск дээрх эмбеддинггүйгээр шинжийн матрицыг шууд угсарна."""
    parts = FEATURE_SETS[feature_set]
    embeds = embed_sequences(seqs, esm_key, device) if "esm" in parts else None
    out = []
    for i, seq in enumerate(seqs):
        blocks = []
        if "onehot" in parts:
            blocks.append(onehot(seq))
        if "physchem" in parts:
            blocks.append(physchem(seq))
        if embeds is not None:
            blocks.append(embeds[i])
        out.append(np.concatenate(blocks, axis=1).astype(np.float32))
    return out


def predict(seqs: list[str], tag: str = "final", device: str | None = None):
    """[(pred_string, probs (L,3))] буцаана."""
    dev = get_device(device)
    model, ckpt = load_checkpoint(tag, dev)
    feats = build_input(seqs, ckpt["features"], ckpt["esm"], str(dev))

    results = []
    for x in feats:
        xt = torch.from_numpy(x).unsqueeze(0).to(dev)
        mask = torch.ones(1, xt.shape[1], dtype=torch.bool, device=dev)
        with torch.no_grad():
            probs = torch.softmax(model(xt, mask), dim=-1)[0].cpu().numpy()
        results.append(("".join(C.SS3[i] for i in probs.argmax(1)), probs))
    return results


def render(name: str, seq: str, pred: str, probs: np.ndarray, width: int = 60) -> str:
    """SEQ / PRED / CONF мөрүүдийг зэрэгцүүлэн хэвлэх хэлбэрт оруулна."""
    conf = probs.max(1)
    conf_line = "".join(str(min(9, int(c * 10))) for c in conf)
    counts = {s: pred.count(s) for s in C.SS3}
    head = (f">{name}  урт={len(seq)}  "
            + "  ".join(f"{s}={counts[s]} ({counts[s] / len(seq):.0%})" for s in C.SS3)
            + f"  дундаж итгэл={conf.mean():.2f}")
    lines = [head]
    for start in range(0, len(seq), width):
        end = start + width
        lines += [
            f"  {start + 1:>4}  SEQ  {seq[start:end]}",
            f"        PRED {pred[start:end]}",
            f"        CONF {conf_line[start:end]}",
            "",
        ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Уургийн хоёрдогч бүтэц таамаглах")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--seq", help="нэг амин хүчлийн дараалал")
    g.add_argument("--fasta", type=Path, help="FASTA файл")
    ap.add_argument("--tag", default="final", help="runs/<tag>/best.pt")
    ap.add_argument("--tsv", type=Path, default=None, help="дэлгэрэнгүй гаралт")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    if args.seq:
        records = [("query", clean(args.seq))]
    else:
        records = [(n, clean(s)) for n, s in read_fasta(args.fasta)]
    records = [(n, s) for n, s in records if s]
    if not records:
        sys.exit("Дараалал олдсонгүй.")

    results = predict([s for _, s in records], args.tag, args.device)

    for (name, seq), (pred, probs) in zip(records, results):
        print(render(name, seq, pred, probs))

    if args.tsv:
        with args.tsv.open("w") as fh:
            fh.write("name\tpos\taa\tpred\tp_H\tp_E\tp_C\n")
            for (name, seq), (pred, probs) in zip(records, results):
                for i, aa in enumerate(seq):
                    p = probs[i]
                    fh.write(f"{name}\t{i + 1}\t{aa}\t{pred[i]}\t"
                             f"{p[0]:.4f}\t{p[1]:.4f}\t{p[2]:.4f}\n")
        print(f"-> {args.tsv}")


if __name__ == "__main__":
    main()
