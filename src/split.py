"""3-р алхам: 30%-ийн ижил төстэй байдлаар кластерлаж, кластерын түвшинд хуваана.

Санамсаргүй хуваалт хийвэл ижил гэр бүлийн (гомолог) уураг train ба test-д
зэрэг орж, Q3 хуурамчаар өндөр гардаг. Тиймээс эхлээд дарааллуудыг
кластерлаад, БҮХЭЛ кластерыг нэг хуваалтад оноодог.

MMseqs2 байвал түүгээр, байхгүй бол k-mer дээр суурилсан ойролцоо
кластерлалтаар ажиллана (локал Windows дээр нөөц хувилбар).

Хэрэглээ:
    python -m src.split --min-seq-id 0.3
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

from src import config as C
from src.dataio import load_chains

K = 3                      # k-mer урт (нөөц кластерлалт)
KMER_THRESHOLD = 0.15      # ~30% ижил төстэй байдлын ойролцоо хэмжүүр


def write_fasta(chains: list[dict], path: Path) -> None:
    with path.open("w") as fh:
        for ch in chains:
            fh.write(f">{ch['id']}\n{ch['seq']}\n")


# ------------------------------------------------------------------ MMseqs2
def cluster_mmseqs(chains: list[dict], min_seq_id: float, cov: float) -> dict[str, str] | None:
    """{гинжний id -> кластерын төлөөлөгч}. MMseqs2 байхгүй бол None."""
    exe = shutil.which("mmseqs")
    if exe is None:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        fasta = tmp / "in.fasta"
        write_fasta(chains, fasta)
        cmd = [exe, "easy-cluster", str(fasta), str(tmp / "res"), str(tmp / "tmp"),
               "--min-seq-id", str(min_seq_id), "-c", str(cov),
               "--cov-mode", "0", "-s", "7.5", "--cluster-reassign"]
        subprocess.run(cmd, check=True, capture_output=True)
        mapping = {}
        for line in (tmp / "res_cluster.tsv").read_text().splitlines():
            rep, member = line.split("\t")[:2]
            mapping[member] = rep
    return mapping


# ------------------------------------------------- нөөц: k-mer greedy кластер
def kmers(seq: str) -> set[str]:
    return {seq[i:i + K] for i in range(len(seq) - K + 1)}


def cluster_kmer(chains: list[dict], threshold: float = KMER_THRESHOLD) -> dict[str, str]:
    """Урт дарааллаас эхлэн шунахай (greedy) кластерлалт.

    Хоёр дараалал хуваалцсан k-mer-ийн эзлэх хувиар ойролцоолно. Энэ нь
    жинхэнэ зэрэгцүүлэлт биш тул MMseqs2-оос сул, гэхдээ гомологийг
    train/test-д хуваахаас сэргийлэхэд хангалттай.
    """
    order = sorted(chains, key=lambda c: -len(c["seq"]))
    reps: list[tuple[str, set[str]]] = []
    index: dict[str, list[int]] = defaultdict(list)   # k-mer -> төлөөлөгчийн индекс
    mapping: dict[str, str] = {}

    for ch in order:
        words = kmers(ch["seq"])
        hits: dict[int, int] = defaultdict(int)
        for w in words:
            for ri in index[w]:
                hits[ri] += 1

        best, best_score = None, 0.0
        for ri, shared in hits.items():
            score = shared / min(len(words), len(reps[ri][1]))
            if score > best_score:
                best, best_score = ri, score

        if best is not None and best_score >= threshold:
            mapping[ch["id"]] = reps[best][0]
        else:
            ri = len(reps)
            reps.append((ch["id"], words))
            mapping[ch["id"]] = ch["id"]
            for w in words:
                index[w].append(ri)
    return mapping


# ---------------------------------------------------------------- хуваалт
def split_clusters(chains: list[dict], mapping: dict[str, str],
                   ratios=(0.8, 0.1, 0.1)) -> dict[str, list[str]]:
    """Кластеруудыг бүхлээр нь train/val/test-д хуваана (үлдэгдлийн тоогоор)."""
    by_cluster: dict[str, list[dict]] = defaultdict(list)
    for ch in chains:
        by_cluster[mapping.get(ch["id"], ch["id"])].append(ch)

    clusters = list(by_cluster.values())
    random.Random(C.SEED).shuffle(clusters)

    total = sum(len(ch["seq"]) for ch in chains)
    targets = [r * total for r in ratios]
    filled = [0.0, 0.0, 0.0]
    out: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    names = ["train", "val", "test"]

    for cluster in clusters:
        size = sum(len(ch["seq"]) for ch in cluster)
        # Зорилтоосоо хамгийн их хоцорч буй хуваалт руу өгнө.
        i = max(range(3), key=lambda j: (targets[j] - filled[j]) / targets[j])
        filled[i] += size
        out[names[i]].extend(ch["id"] for ch in cluster)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-seq-id", type=float, default=0.3)
    ap.add_argument("--cov", type=float, default=0.8)
    ap.add_argument("--force-kmer", action="store_true", help="MMseqs2-г алгасах")
    args = ap.parse_args()

    chains = load_chains()
    mapping = None if args.force_kmer else cluster_mmseqs(chains, args.min_seq_id, args.cov)
    method = "mmseqs2"
    if mapping is None:
        print("MMseqs2 олдсонгүй -> k-mer дээр суурилсан ойролцоо кластерлалт.")
        mapping = cluster_kmer(chains)
        method = "kmer-greedy"

    n_clusters = len(set(mapping.values()))
    split = split_clusters(chains, mapping)

    payload = {"method": method, "min_seq_id": args.min_seq_id,
               "n_clusters": n_clusters, "clusters": mapping, "split": split}
    out = C.PROCESSED / "split.json"
    out.write_text(json.dumps(payload))

    print(f"Кластерлалт: {method}, {len(chains)} гинж -> {n_clusters} кластер")
    for name, ids in split.items():
        res = sum(len(ch["seq"]) for ch in chains if ch["id"] in set(ids))
        print(f"  {name:5s}: {len(ids):5d} гинж, {res:7d} үлдэгдэл")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
