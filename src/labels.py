"""2-р алхам: DSSP ажиллуулж 8 төлөвийн шошгыг 3 төлөвт (H/E/C) буулгана.

Гаралт: data/processed/chains.jsonl, мөр бүр нэг гинж:
    {"id": "1ABC.A", "seq": "...", "ss8": "...", "ss3": "...", "acc": [...]}
`ss3` дотор '-' тэмдэг нь оноолтгүй (алдагдлаас хасагдах) үлдэгдлийг заана.

Хоёр арга:
  * mkdssp (үндсэн, 8 төлөв) — Colab дээр `apt-get install -y dssp`.
  * pydssp (нөөц, зөвхөн H/E/C) — mkdssp байхгүй Windows дээр.
Хэрэглээ:
    python -m src.labels --method auto
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from Bio.PDB.DSSP import make_dssp_dict
from tqdm import tqdm

from src import config as C

DSSP_BIN = shutil.which("mkdssp") or shutil.which("dssp")


def run_dssp(cif: Path) -> dict | None:
    """mmCIF дээр mkdssp ажиллуулж сонгодог DSSP гаралтыг унших."""
    if DSSP_BIN is None:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "out.dssp"
        # mkdssp 4.x-д --output-format шаардлагатай, 2/3.x-д байхгүй.
        for cmd in (
            [DSSP_BIN, "--output-format", "dssp", str(cif), str(out)],
            [DSSP_BIN, str(cif), str(out)],
        ):
            try:
                subprocess.run(cmd, check=True, capture_output=True, timeout=300)
            except Exception:
                continue
            if out.exists() and out.stat().st_size > 0:
                try:
                    return make_dssp_dict(str(out))[0]
                except Exception:
                    return None
    return None


def run_pydssp(cif: Path) -> dict[str, list[tuple]] | None:
    """Нөөц арга: backbone координатаас шууд H/E/C оноох (pydssp).

    mkdssp-ээс ялгаатай нь зөвхөн 3 төлөв гаргадаг тул ss8 нь H/E/'-' байна.
    """
    import numpy as np
    import pydssp
    from Bio.PDB import MMCIFParser
    from Bio.PDB.Polypeptide import protein_letters_3to1

    structure = MMCIFParser(QUIET=True).get_structure("x", str(cif))
    model = next(structure.get_models())

    out: dict[str, list[tuple]] = {}
    for chain in model:
        coords, meta = [], []
        for res in chain:
            name = res.get_resname().upper()
            if name not in protein_letters_3to1:
                continue
            try:
                backbone = [res[a].get_coord() for a in ("N", "CA", "C", "O")]
            except KeyError:                      # дутуу backbone
                continue
            coords.append(backbone)
            meta.append((res.id[1], res.id[2], protein_letters_3to1[name]))
        if len(coords) < C.MIN_LEN:
            continue
        arr = np.asarray(coords, dtype=np.float32)
        idx = np.asarray([m[0] for m in meta])    # гинжний тасалдлыг заана
        ss = pydssp.assign(arr, out_type="c3", residue_index=idx)
        out[chain.id] = [(num, icode, aa, str(s), 0.0)
                         for (num, icode, aa), s in zip(meta, ss)]
    return out or None


def chains_from_dssp(dssp: dict) -> dict[str, list[tuple]]:
    """DSSP толийг гинж тус бүрээр эрэмбэлсэн үлдэгдлийн жагсаалт болгоно."""
    by_chain: dict[str, list[tuple]] = defaultdict(list)
    for (chain_id, res_id), vals in dssp.items():
        aa, ss, acc = vals[0], vals[1], vals[2]
        if aa == "!":                      # гинжний тасалдлын тэмдэглэгээ
            continue
        # SS гүүртэй цистеиныг DSSP жижиг үсгээр бичдэг
        aa = "C" if aa.islower() else aa.upper()
        by_chain[chain_id].append((res_id[1], res_id[2], aa, ss, acc))
    for recs in by_chain.values():
        recs.sort(key=lambda r: (r[0], r[1]))
    return by_chain


def encode(records: list[tuple]) -> tuple[str, str, str, list[float]]:
    """Үлдэгдлийн жагсаалтаас seq / ss8 / ss3 / acc гаргана."""
    seq, ss8, ss3, acc = [], [], [], []
    for _num, _icode, aa, ss, a in records:
        known = aa in C.AA_IDX
        seq.append(aa if known else "X")
        s8 = ss if ss and ss != " " else "-"
        ss8.append(s8 if s8 in C.SS8_IDX else "-")
        # Стандарт бус үлдэгдлийг алдагдлын тооцооноос хасна (mask).
        ss3.append(C.DSSP8_TO_3.get(s8, "C") if known else "-")
        acc.append(float(a) if isinstance(a, (int, float)) else 0.0)
    return "".join(seq), "".join(ss8), "".join(ss3), acc


def assign_entry(cif: Path, method: str) -> dict[str, list[tuple]] | None:
    """Сонгосон аргаар гинж бүрийн үлдэгдлийн оноолтыг гаргана."""
    if method in ("auto", "dssp"):
        dssp = run_dssp(cif)
        if dssp:
            return chains_from_dssp(dssp)
        if method == "dssp":
            return None
    try:
        return run_pydssp(cif)
    except Exception:
        return None


def process_entry(entry: str, wanted: set[str], method: str) -> list[dict]:
    """Нэг PDB entry-ээс шүүлтүүрт нийцэх гинжүүдийг гаргана."""
    cif = C.RAW / f"{entry}.cif"
    if not cif.exists():
        return []
    assigned = assign_entry(cif, method)
    if not assigned:
        return []

    out = []
    for chain_id, records in assigned.items():
        if not (C.MIN_LEN <= len(records) <= C.MAX_LEN):
            continue
        seq, ss8, ss3, acc = encode(records)
        if ss3.count("-") / len(ss3) > C.MAX_MASK_FRAC:
            continue
        out.append({"id": f"{entry}.{chain_id}", "seq": seq, "ss8": ss8,
                    "ss3": ss3, "acc": acc})

    # Хайлтаар хүсэгдсэн гинж байвал түүнийг, үгүй бол эхнийхийг авна.
    preferred = [c for c in out if c["id"] in wanted]
    return preferred[:1] if preferred else out[:1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--method", default="auto", choices=["auto", "dssp", "pydssp"])
    args = ap.parse_args()

    if args.method != "pydssp" and DSSP_BIN is None:
        print("mkdssp олдсонгүй -> pydssp (зөвхөн H/E/C). "
              "Colab дээр: !apt-get install -y dssp")

    raw_list = json.loads((C.PROCESSED / "chains_raw.json").read_text())
    wanted = set(raw_list)
    entries = sorted({c.split(".")[0] for c in raw_list})

    rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(process_entry, e, wanted, args.method) for e in entries]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="dssp", unit="entry"):
            rows.extend(fut.result())

    out = C.PROCESSED / "chains.jsonl"
    with out.open("w") as fh:
        for row in sorted(rows, key=lambda r: r["id"]):
            fh.write(json.dumps(row) + "\n")

    total = sum(len(r["ss3"]) for r in rows)
    counts = {s: sum(r["ss3"].count(s) for r in rows) for s in "HEC-"}
    print(f"Гинж: {len(rows)} ({len(entries)} entry-ээс), үлдэгдэл: {total}")
    for s, n in counts.items():
        name = {"-": "mask"}.get(s, s)
        print(f"  {name}: {n:>8} ({n / max(total, 1):.1%})")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
