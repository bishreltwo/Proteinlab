"""5-р алхам: суурь загвараас эцсийн загвар хүртэлх ахиц.

Загвар бүрийн сайжралыг ТУСАД НЬ хэмжихийн тулд дараах дарааллаар сургана:

  1. mlp + onehot+physchem  — сонгодог "цонхтой MLP" суурь загвар
  2. mlp + all              — ESM-2 эмбеддинг нэмсний нөлөө
  3. cnn + all              — dilated CNN (контекст)
  4. cnn_bilstm + all       — хол зайн хамаарал
  5. cnn_transformer + all  — анхаарлын механизм

Хэрэглээ:
    python -m src.compare --esm 35M --epochs 30
"""
from __future__ import annotations

import argparse
import json

from src import config as C
from src.evaluate import evaluate
from src.report import bar_chart, markdown_table, print_ranking, results_dir
from src.train import train_run

STEPS = [
    ("mlp", "onehot+physchem"),
    ("mlp", "all"),
    ("cnn", "all"),
    ("cnn_bilstm", "all"),
    ("cnn_transformer", "all"),
]
BASELINE = "mlp | onehot+physchem"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--esm", default="35M", choices=list(C.ESM_MODELS))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    rows = []
    for model_name, features in STEPS:
        tag = f"cmp_{model_name}_{features.replace('+', '_')}"
        print(f"\n########## {model_name} | {features} ##########")
        summary = train_run(model_name=model_name, features=features, esm=args.esm,
                            epochs=args.epochs, batch_size=args.batch_size,
                            patience=args.patience, tag=tag, device=args.device)
        res = evaluate(tag, "test", examples=0, device=args.device, verbose=False)
        res["step"] = f"{model_name} | {features}"
        res["n_params"] = summary["n_params"]
        res["minutes"] = summary["minutes"]
        rows.append(res)
        print(f"  -> test Q3 = {res['q3']:.4f}, SOV = {res['sov']['overall']:.1f}")

    best = max(rows, key=lambda r: r["q3"])
    out_dir = results_dir("compare")
    (out_dir / "results.json").write_text(json.dumps(rows, indent=1))
    markdown_table(
        rows, out_dir / "compare.md",
        title="Суурь загвараас эцсийн загвар хүртэл",
        intro=(f"ESM-2 `{args.esm}`, бүх туршилтад ижил хуваалт. Мөр бүр нэг л "
               "зүйлээр өмнөхөөсөө ялгаатай тул ахиц нь тусад нь хэмжигдэнэ."),
        label_key="step", label_header="Алхам", baseline=BASELINE)
    bar_chart(rows, C.FIGS / "compare.png", "Загварын ахиц (test Q3)",
              label_key="step", highlight=best["step"])

    print("\n=== Загваруудын харьцуулалт ===")
    print_ranking(rows, "step", BASELINE)
    print(f"\nШилдэг: {best['step']} (Q3={best['q3']:.4f}, tag={best['tag']})")
    print(f"Эцсийн загвар болгон хуулах:  runs/{best['tag']} -> runs/final")
    print(f"-> {out_dir/'compare.md'}, {C.FIGS/'compare.png'}")


if __name__ == "__main__":
    main()
