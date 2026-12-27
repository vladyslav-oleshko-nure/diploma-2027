"""
check.py - перевірка відтворюваності: усі зображення тестової вибірки з dataset.zip проходять
через підготовку і модель на Pi; результат порівнюється з прогнозами, отриманими в Colab
(predictions_test.csv запуску e4_raw_s44, файл check_expected.csv).
Запуск на Pi:  ~/qc/venv/bin/python ~/qc/scripts/check.py ~/qc/data/dataset.zip
"""
import csv
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

import common as C
from classifier import Classifier


def macro_f1(y, p, k):
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k).astype(float)
    tp = np.diag(cm)
    P = np.divide(tp, cm.sum(0), out=np.zeros(k), where=cm.sum(0) > 0)
    R = np.divide(tp, cm.sum(1), out=np.zeros(k), where=cm.sum(1) > 0)
    F = np.divide(2 * P * R, P + R, out=np.zeros(k), where=(P + R) > 0)
    return F.mean()


def main():
    cfg = C.load_config()
    zpath = Path(sys.argv[1]).expanduser()
    exp_path = Path(__file__).with_name("check_expected.csv")
    rows = list(csv.DictReader(open(exp_path, encoding="utf-8")))
    clf = Classifier(cfg)
    cls = clf.classes
    z = zipfile.ZipFile(zpath)
    by_name = {Path(m.filename).name: m for m in z.infolist() if not m.is_dir() and "__MACOSX" not in m.filename}

    y, p_pi, p_col, p_adj_pi, diffs, times, missing = [], [], [], [], [], [], []
    for r in rows:
        m = by_name.get(r["file"])
        if m is None:
            missing.append(r["file"])
            continue
        im = Image.open(io.BytesIO(z.read(m)))
        x, _ = clf.prepare(im)
        res = clf.predict(x)
        pv = np.array([res["probs"][c] for c in cls])
        pc = np.array([float(r[f"p_{c}"]) for c in cls])
        y.append(cls.index(r["true"]))
        p_pi.append(int(pv.argmax()))
        p_adj_pi.append(cls.index(res["class"]))
        p_col.append(int(pc.argmax()))
        diffs.append(float(np.abs(pv - pc).max()))
        times.append(res["infer_ms"])
    y, p_pi, p_col, p_adj_pi = map(np.array, (y, p_pi, p_col, p_adj_pi))
    bad = clf.bad
    defect_rec = lambda pred: float((bad[y] & bad[pred]).sum() / bad[y].sum())
    out = {
        "images": int(len(y)), "missing": len(missing),
        "class_agreement_with_colab": round(float((p_pi == p_col).mean()), 4),
        "max_abs_prob_diff": round(max(diffs), 6), "mean_abs_prob_diff": round(float(np.mean(diffs)), 8),
        "macro_f1_pi": round(float(macro_f1(y, p_pi, len(cls))), 4),
        "macro_f1_colab": round(float(macro_f1(y, p_col, len(cls))), 4),
        "accuracy_pi": round(float((p_pi == y).mean()), 4),
        "defect_recall_k1": round(defect_rec(p_pi), 4),
        "defect_recall_k": round(defect_rec(p_adj_pi), 4), "k_bad": clf.k,
        "macro_f1_k": round(float(macro_f1(y, p_adj_pi, len(cls))), 4),
        "infer_ms_mean": round(float(np.mean(times)), 2), "infer_ms_median": round(float(np.median(times)), 2),
        "system": C.sysinfo(), "model": cfg["model"],
    }
    C.LOGS.mkdir(parents=True, exist_ok=True)
    js = C.LOGS / f"check_{C.stamp()}.json"
    js.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Тестова вибірка: {out['images']} зображень (не знайдено в архіві: {out['missing']})")
    print(f"Збіг класу з Colab: {out['class_agreement_with_colab'] * 100:.2f} %, "
          f"макс. різниця ймовірностей {out['max_abs_prob_diff']:.2e}")
    print(f"macro-F1 на Pi {out['macro_f1_pi'] * 100:.1f} % (у Colab {out['macro_f1_colab'] * 100:.1f} %), "
          f"accuracy {out['accuracy_pi'] * 100:.1f} %")
    print(f"Знайдено дефектів: без зсуву {out['defect_recall_k1'] * 100:.1f} %, з k={clf.k} "
          f"{out['defect_recall_k'] * 100:.1f} % (macro-F1 {out['macro_f1_k'] * 100:.1f} %)")
    print(f"Класифікація одного зображення: в середньому {out['infer_ms_mean']} мс")
    print("FILES: " + C.rel(js))


if __name__ == "__main__":
    main()
