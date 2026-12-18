"""Сайжруулалт Е: Ablation — шинж тус бүрийн хувь нэмрийг хэмжих.

Ижил архитектур, ижил хуваалт, ижил гиперпараметр дээр зөвхөн ОРОЛТЫН
шинжийг сольж сургана. Асуулт: аль шинж хамгийн их хувь нэмэр оруулдаг вэ?

Хэрэглээ:
    python -m src.ablation --model cnn_bilstm --esm 35M --epochs 30
"""
from __future__ import annotations

import argparse
import json

from src import config as C
from src.evaluate import evaluate
from src.report import bar_chart, markdown_table, print_ranking, results_dir
from src.train import train_run

# Энгийнээс нийлмэл рүү — илтгэлийн хүснэгтийн дараалал
DEFAULT_SETS = [
    "onehot",
    "physchem",
    "onehot+physchem",
    "esm",
    "onehot+esm",
    "physchem+esm",
    "all",
]
FULL = "all"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cnn_bilstm")
    ap.add_argument("--esm", default="35M", choices=list(C.ESM_MODELS))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--sets", nargs="*", default=DEFAULT_SETS)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    rows = []
    for fs in args.sets:
        tag = f"abl_{args.model}_{fs.replace('+', '_')}"
        print(f"\n########## ablation: {fs} ##########")
        summary = train_run(model_name=args.model, features=fs, esm=args.esm,
                            epochs=args.epochs, batch_size=args.batch_size,
                            patience=args.patience, tag=tag, device=args.device)
        res = evaluate(tag, "test", examples=0, device=args.device, verbose=False)
        res["n_params"] = summary["n_params"]
        res["minutes"] = summary["minutes"]
        rows.append(res)
        print(f"  -> test Q3 = {res['q3']:.4f}, SOV = {res['sov']['overall']:.1f}")

    out_dir = results_dir("ablation")
    meta = {"model": args.model, "esm": args.esm, "epochs": args.epochs}
    (out_dir / "results.json").write_text(json.dumps({"meta": meta, "rows": rows},
                                                     indent=1))
    markdown_table(
        rows, out_dir / "ablation.md",
        title="Ablation: аль шинж хамгийн их хувь нэмэр оруулдаг вэ?",
        intro=(f"Загвар `{args.model}`, ESM-2 `{args.esm}`, бүх туршилтад ижил "
               "хуваалт ба ижил гиперпараметр. Зөвхөн оролтын шинж өөрчлөгдсөн."),
        label_key="features", label_header="Шинжийн багц", baseline=FULL)
    bar_chart(rows, C.FIGS / "ablation.png", "Ablation: оролтын шинжийн нөлөө",
              label_key="features", highlight=FULL)

    print("\n=== Ablation дүгнэлт ===")
    print_ranking(rows, "features", FULL)
    print(f"\n-> {out_dir/'ablation.md'}, {C.FIGS/'ablation.png'}")


if __name__ == "__main__":
    main()
