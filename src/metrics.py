"""7-р алхам: хэмжүүрүүд — Q3, анги бүрийн precision/recall, confusion matrix, SOV.

Бүх функц оноолтгүй (IGNORE_INDEX) үлдэгдлийг аль хэдийн хассан, нэг хэмжээст
numpy массив хүлээн авна.
"""
from __future__ import annotations

import numpy as np

from src import config as C

N_CLASSES = len(C.SS3)


def q3(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Зөв таамагласан үлдэгдлийн эзлэх хувь."""
    return float((y_true == y_pred).mean()) if len(y_true) else 0.0


def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """(3, 3) матриц: мөр = жинхэнэ, багана = таамаглал."""
    m = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    np.add.at(m, (y_true, y_pred), 1)
    return m


def per_class(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, dict[str, float]]:
    """Анги бүрийн precision / recall / F1 / дэмжлэг."""
    m = confusion(y_true, y_pred)
    out = {}
    for i, name in enumerate(C.SS3):
        tp = m[i, i]
        prec = tp / m[:, i].sum() if m[:, i].sum() else 0.0
        rec = tp / m[i, :].sum() if m[i, :].sum() else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out[name] = {"precision": float(prec), "recall": float(rec),
                     "f1": float(f1), "support": int(m[i, :].sum())}
    return out


# ---------------------------------------------------------------------- SOV
def segments(labels: np.ndarray, cls: int) -> list[tuple[int, int]]:
    """[(эхлэл, төгсгөл)) хэлбэрийн сегментүүд."""
    out, start = [], None
    for i, v in enumerate(labels):
        if v == cls and start is None:
            start = i
        elif v != cls and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(labels)))
    return out


def sov_dataset(pairs: list[tuple[np.ndarray, np.ndarray]]) -> dict[str, float]:
    """SOV'99 (Zemla et al.) — сегментийн давхцлын хэмжүүр, 0..100.

    Сегмент нь гинжээр тодорхойлогддог тул гинж бүрийг тусад нь задалж,
    нийлбэрийг нь төгсгөлд нь нэгтгэнэ.
    """
    totals = np.zeros(N_CLASSES)      # сегментийн жигнэсэн нийлбэр
    norms = np.zeros(N_CLASSES)       # N(s)
    for y_true, y_pred in pairs:
        for cls in range(N_CLASSES):
            prd = segments(y_pred, cls)
            for s1 in segments(y_true, cls):
                len1 = s1[1] - s1[0]
                overlapping = [s2 for s2 in prd if s2[0] < s1[1] and s1[0] < s2[1]]
                # N(s)-д давхцсан хос бүрээр s1-ийн урт нэмэгдэнэ
                # (давхцалгүй бол нэг л удаа).
                norms[cls] += len1 * max(len(overlapping), 1)
                for s2 in overlapping:
                    minov = min(s1[1], s2[1]) - max(s1[0], s2[0])
                    maxov = max(s1[1], s2[1]) - min(s1[0], s2[0])
                    len2 = s2[1] - s2[0]
                    delta = min(maxov - minov, minov, len1 // 2, len2 // 2)
                    totals[cls] += (minov + delta) / maxov * len1
    res = {name: float(100 * totals[i] / norms[i]) if norms[i] else 0.0
           for i, name in enumerate(C.SS3)}
    res["overall"] = float(100 * totals.sum() / norms.sum()) if norms.sum() else 0.0
    return res


def sov(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Нэг гинжний SOV."""
    return sov_dataset([(y_true, y_pred)])


def format_confusion(m: np.ndarray) -> str:
    """Терминалд хэвлэх хүснэгт (мөр = жинхэнэ, багана = таамаглал)."""
    lines = ["        " + "".join(f"{p:>9}" for p in C.SS3) + "      нийт"]
    for i, name in enumerate(C.SS3):
        row = m[i]
        lines.append(f"  {name}   " + "".join(f"{v:>9d}" for v in row) + f"{row.sum():>10d}")
    return "\n".join(lines)
