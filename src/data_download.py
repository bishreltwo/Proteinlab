"""1-р алхам: RCSB PDB-ээс гинжний жагсаалт татаж, mmCIF файлуудыг хадгална.

Шүүлтүүр: X-ray, нарийвчлал <= 2.0 A, уургийн гинж, 60-300 үлдэгдэл.
Нэг PDB entry-ээс зөвхөн нэг гинж авна (илүүдэл давхцлыг багасгах).

Хэрэглээ:
    python -m src.data_download --n-chains 4000
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from tqdm import tqdm

from src import config as C

SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
FILE_URL = "https://files.rcsb.org/download/{pdb_id}.cif.gz"
PAGE = 1000


def _terminal(attribute: str, operator: str, value) -> dict:
    return {
        "type": "terminal",
        "service": "text",
        "parameters": {"attribute": attribute, "operator": operator, "value": value},
    }


def build_query(start: int, rows: int) -> dict:
    """Даалгаврын шүүлтүүрийг RCSB Search API-ийн query болгоно."""
    nodes = [
        _terminal("exptl.method", "exact_match", "X-RAY DIFFRACTION"),
        _terminal("rcsb_entry_info.resolution_combined", "less_or_equal", C.MAX_RES),
        _terminal("entity_poly.rcsb_entity_polymer_type", "exact_match", "Protein"),
        _terminal(
            "entity_poly.rcsb_sample_sequence_length",
            "range",
            {"from": C.MIN_LEN, "to": C.MAX_LEN, "include_lower": True, "include_upper": True},
        ),
    ]
    return {
        "query": {"type": "group", "logical_operator": "and", "nodes": nodes},
        "return_type": "polymer_instance",
        "request_options": {
            "paginate": {"start": start, "rows": rows},
            "results_content_type": ["experimental"],
            "sort": [{"sort_by": "score", "direction": "desc"}],
        },
    }


def search_chains(target: int, session: requests.Session, oversample: int = 3) -> list[str]:
    """`1ABC.A` хэлбэрийн гинжний ID-ууд. Entry бүрээс эхний гинжийг л авна.

    Хайлтын үр дүн нь дарааллаараа ирдэг тул (102L, 102M, ... гэх мэт) эхний
    N нь ижил уургийн мутантуудаар дүүрдэг. Тиймээс шаардлагатайгаас
    `oversample` дахин олныг аваад санамсаргүйгээр түүвэрлэнэ.
    """
    pool: list[str] = []
    seen_entries: set[str] = set()
    start = 0
    want = target * max(oversample, 1)
    with tqdm(total=want, desc="search", unit="chain") as bar:
        while len(pool) < want:
            r = session.post(SEARCH_URL, json=build_query(start, PAGE), timeout=60)
            r.raise_for_status()
            hits = r.json().get("result_set", [])
            if not hits:
                break
            for hit in hits:
                ident = hit["identifier"]          # "1ABC.A"
                entry = ident.split(".")[0]
                if entry in seen_entries:
                    continue
                seen_entries.add(entry)
                pool.append(ident)
                bar.update(1)
                if len(pool) >= want:
                    break
            start += PAGE
    return random.sample(pool, min(target, len(pool)))


def download_cif(pdb_id: str, session: requests.Session) -> bool:
    """mmCIF-г татаж задлан data/raw/<id>.cif болгон хадгална."""
    out = C.RAW / f"{pdb_id}.cif"
    if out.exists() and out.stat().st_size > 0:
        return True
    try:
        r = session.get(FILE_URL.format(pdb_id=pdb_id), timeout=120)
        r.raise_for_status()
        out.write_bytes(gzip.decompress(r.content))
        return True
    except Exception:
        out.unlink(missing_ok=True)
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-chains", type=int, default=4000, help="татах гинжний тоо")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    random.seed(C.SEED)
    session = requests.Session()
    session.headers["User-Agent"] = "bioinf-ss-coursework/1.0"

    chains = search_chains(args.n_chains, session)
    print(f"Хайлтаар олдсон гинж: {len(chains)}")

    entries = sorted({c.split(".")[0] for c in chains})
    ok: set[str] = set()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(download_cif, e, session): e for e in entries}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="download", unit="cif"):
            if fut.result():
                ok.add(futs[fut])

    chains = [c for c in chains if c.split(".")[0] in ok]
    out = C.PROCESSED / "chains_raw.json"
    out.write_text(json.dumps(chains, indent=1))
    print(f"Амжилттай татсан: {len(ok)} entry / {len(chains)} гинж -> {out}")


if __name__ == "__main__":
    main()
