"""Вибір коефіцієнта зсуву порогу k для робочої моделі (e4_raw_s44).

Ймовірності трьох класів *_bad множаться на k, після чого обирається клас з
найбільшою ймовірністю. k підбирається лише на валідаційній вибірці: найменше
значення з сітки 1,0; 1,25; ...; 3,0, за якого повнота дефектів (після зведення
шести класів до двох станів якості) не нижча за 80 %. Тестова вибірка
оцінюється один раз - для k = 1 і для обраного k.

Використання:
    python threshold_k.py results/e4_raw_s44/predictions_val.csv results/e4_raw_s44/predictions_test.csv
"""
import csv
import sys

import numpy as np

CLASSES = ["controller_good", "controller_bad", "motors_good",
           "motors_bad", "power_good", "power_bad"]
BAD = [1, 3, 5]
GRID = [round(1.0 + 0.25 * i, 2) for i in range(9)]  # 1,0 ... 3,0
TARGET = 0.80


def load(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    p = np.array([[float(r["p_" + c]) for c in CLASSES] for r in rows])
    y = np.array([CLASSES.index(r["true"]) for r in rows])
    return p, y


def evaluate(p, y, k):
    q = p.copy()
    q[:, BAD] *= k
    pred = q.argmax(1)
    f1, rec = [], []
    for c in range(len(CLASSES)):
        tp = np.sum((pred == c) & (y == c))
        fp = np.sum((pred == c) & (y != c))
        fn = np.sum((pred != c) & (y == c))
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
        rec.append(rc)
    tb, pb = np.isin(y, BAD), np.isin(pred, BAD)
    n = len(y)
    return {
        "macro_f1": 100 * np.mean(f1),
        "accuracy": 100 * np.mean(pred == y),
        "defect_recall": 100 * np.sum(tb & pb) / np.sum(tb),
        "defect_precision": 100 * np.sum(tb & pb) / max(np.sum(pb), 1),
        "escape_rate": 100 * np.sum(tb & ~pb) / n,
        "overkill_rate": 100 * np.sum(~tb & pb) / n,
        **{"recall_" + CLASSES[c]: 100 * rec[c] for c in BAD},
    }


def show(title, m):
    print(title)
    for key, val in m.items():
        print(f"  {key:24s} {val:6.1f}")


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    pv, yv = load(sys.argv[1])
    pt, yt = load(sys.argv[2])
    print("Валідаційна вибірка:  k   повнота дефектів, %   overkill, %")
    chosen = None
    for k in GRID:
        m = evaluate(pv, yv, k)
        print(f"                   {k:5.2f}   {m['defect_recall']:6.1f}             {m['overkill_rate']:5.1f}")
        if chosen is None and m["defect_recall"] >= 100 * TARGET:
            chosen = k
    if chosen is None:
        sys.exit("Жодне k із сітки не дає потрібної повноти")
    print(f"\nОбрано k = {chosen}\n")
    show("Тестова вибірка, k = 1:", evaluate(pt, yt, 1.0))
    show(f"Тестова вибірка, k = {chosen}:", evaluate(pt, yt, chosen))


if __name__ == "__main__":
    main()
