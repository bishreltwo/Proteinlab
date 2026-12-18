"""Туршилтын үр дүнг хүснэгт ба зураг болгон гаргах нийтлэг функцууд."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src import config as C  # noqa: E402


def bar_chart(rows: list[dict], path: Path, title: str, label_key: str,
              highlight: str | None = None) -> None:
    """Q3-г хэвтээ баганан диаграмаар харуулна."""
    rows = sorted(rows, key=lambda r: r["q3"])
    names = [r[label_key] for r in rows]
    vals = [r["q3"] for r in rows]
    colors = ["tab:green" if n == highlight else "tab:blue" for n in names]

    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(rows) + 2))
    bars = ax.barh(names, vals, color=colors)
    ax.axvline(0.75, ls="--", c="gray", lw=1, label="шаардлага 0.75")
    ax.set_xlim(0.4, max(1.0, max(vals) + 0.06))
    ax.set_xlabel("Test Q3")
    ax.set_title(title)
    for bar, v in zip(bars, vals):
        ax.text(v + 0.004, bar.get_y() + bar.get_height() / 2, f"{v:.3f}",
                va="center", fontsize=9)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def markdown_table(rows: list[dict], path: Path, title: str, intro: str,
                   label_key: str, label_header: str,
                   baseline: str | None = None) -> str:
    """Үр дүнгийн markdown хүснэгт бичиж, текстийг нь буцаана."""
    base_q3 = next((r["q3"] for r in rows if r[label_key] == baseline), None)
    lines = [
        f"# {title}", "", intro, "",
        f"| {label_header} | Хэмжээс | Параметр | Test Q3 | Δ | SOV | "
        "Q3(H) | Q3(E) | Q3(C) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        delta = ("—" if base_q3 is None or r[label_key] == baseline
                 else f"{r['q3'] - base_q3:+.3f}")
        rec = r["per_class"]
        params = f"{r.get('n_params', 0):,}" if r.get("n_params") else "—"
        lines.append(
            f"| `{r[label_key]}` | {r['dim']} | {params} | **{r['q3']:.3f}** | "
            f"{delta} | {r['sov']['overall']:.1f} | {rec['H']['recall']:.3f} | "
            f"{rec['E']['recall']:.3f} | {rec['C']['recall']:.3f} |")
    lines += ["", "Q3(H/E/C) нь тухайн ангийн recall. "
              f"Δ нь `{baseline}`-тай харьцуулсан зөрүү." if baseline else "",
              ""]
    text = "\n".join(lines)
    path.write_text(text, encoding="utf-8")
    return text


def print_ranking(rows: list[dict], label_key: str, baseline: str | None = None) -> None:
    base_q3 = next((r["q3"] for r in rows if r[label_key] == baseline), None)
    for r in sorted(rows, key=lambda r: -r["q3"]):
        delta = "" if base_q3 is None else f"  Δ={r['q3'] - base_q3:+.4f}"
        print(f"  {r[label_key]:<24} Q3={r['q3']:.4f}{delta}  "
              f"SOV={r['sov']['overall']:.1f}  (хэмжээс {r['dim']})")


def results_dir(name: str) -> Path:
    path = C.RUNS / name
    path.mkdir(parents=True, exist_ok=True)
    return path
