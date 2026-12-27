"""
qc_inspect.py - одна оцінка паяння: знімок -> обрізання -> класифікація -> журнал.
Запуск на Pi:  ~/qc/venv/bin/python ~/qc/scripts/qc_inspect.py --node power --state bad --note-b64 ...
(назва не inspect.py, бо так називається стандартний модуль Python)
"""
import argparse
import base64
import csv
import json
import time

from PIL import Image

import common as C
from classifier import Classifier

NODES = {"power": "живлення", "motors": "мотори", "controller": "контролер"}
COLS = ["time", "id", "source", "node", "state", "note", "crop_px", "verdict", "class", "verdict_base",
        "class_base", "p_defect", "p_controller_good", "p_controller_bad", "p_motors_good", "p_motors_bad",
        "p_power_good", "p_power_bad", "component_match", "k_bad", "model", "t_capture_s", "t_prepare_ms",
        "t_load_ms", "t_infer_ms", "temp_c", "arm_mhz", "throttled", "exposure_us", "analogue_gain", "lux",
        "lens_position", "file_full", "file_crop"]


def main():
    cfg = C.load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--node", default="other", choices=list(NODES) + ["other"])
    ap.add_argument("--state", default="unknown", choices=["bad", "good", "unknown"])
    ap.add_argument("--note-b64", default="", help="примітка в base64 (щоб не ламалися лапки й кирилиця)")
    ap.add_argument("--size", type=int, default=cfg["crop_px"])
    ap.add_argument("--file", help="оцінити готовий файл замість знімка (без обрізання)")
    a = ap.parse_args()
    note = base64.b64decode(a.note_b64).decode("utf-8") if a.note_b64 else ""

    C.CAPTURES.mkdir(parents=True, exist_ok=True)
    C.LOGS.mkdir(parents=True, exist_ok=True)
    clf = Classifier(cfg)
    st = C.stamp()
    rid = f"insp_{st}_{a.node}_{a.state}"
    meta, t_cap = {}, 0.0

    if a.file:
        src, full = "file", a.file
        im = Image.open(a.file)
        size = None
    else:
        src = "camera"
        full = C.CAPTURES / f"{rid}.jpg"
        meta, t_cap = C.capture(full, cfg)
        im = Image.open(full).convert("RGB")
        box = C.crop_box(im.width, im.height, a.size)
        im = im.crop(box)
        size = box[2] - box[0]

    t0 = time.perf_counter()
    x, sq = clf.prepare(im)
    t_prep = (time.perf_counter() - t0) * 1000
    r = clf.predict(x)
    crop_file = C.CAPTURES / f"{rid}_crop.jpg"
    im.save(crop_file, quality=95)
    sq.save(C.CAPTURES / f"{rid}_model{clf.size}.png")
    sysi = C.sysinfo()

    row = {"time": st, "id": rid, "source": src, "node": a.node, "state": a.state, "note": note,
           "crop_px": size, "verdict": r["verdict"], "class": r["class"], "verdict_base": r["verdict_base"],
           "class_base": r["class_base"], "p_defect": r["p_defect"],
           **{f"p_{c}": v for c, v in r["probs"].items()},
           "component_match": "" if a.node == "other" else int(r["component"] == a.node),
           "k_bad": clf.k, "model": cfg["model"], "t_capture_s": round(t_cap, 2), "t_prepare_ms": round(t_prep, 1),
           "t_load_ms": round(clf.load_ms, 1), "t_infer_ms": r["infer_ms"], **sysi,
           "exposure_us": meta.get("ExposureTime"), "analogue_gain": meta.get("AnalogueGain"),
           "lux": meta.get("Lux"), "lens_position": meta.get("LensPosition"),
           "file_full": str(full), "file_crop": C.rel(crop_file)}
    log = C.LOGS / "inspect_log.csv"
    new = not log.exists()
    with open(log, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k) for k in COLS})
    js = C.LOGS / f"{rid}.json"
    js.write_text(json.dumps({**row, "probs": r["probs"], "camera": meta}, ensure_ascii=False, indent=2),
                  encoding="utf-8")

    # ---- короткий звіт
    verdict = "ДЕФЕКТ (bad)" if r["verdict"] == "bad" else "ГОДНА (good)"
    print(f"Вердикт: {verdict}   клас: {r['class']}   ймовірність дефекту: {r['p_defect'] * 100:.1f} %")
    if r["verdict_base"] != r["verdict"]:
        print(f"  (без зсуву порогу було б: {r['verdict_base']}, клас {r['class_base']})")
    if a.node != "other" and r["component"] != a.node:
        print(f"  Увага: модель вважає, що це {NODES.get(r['component'], r['component'])}, а не {NODES[a.node]}")
    print("  Ймовірності: " + ", ".join(f"{c} {v * 100:.1f}%" for c, v in r["probs"].items()))
    print(f"  Час: знімок {t_cap:.2f} с, підготовка {t_prep:.0f} мс, класифікація {r['infer_ms']:.0f} мс; "
          f"CPU {sysi['temp_c']} °C, {sysi['arm_mhz']} МГц, throttled={sysi['throttled']}")
    print("FILES: " + " ".join([C.rel(crop_file), C.rel(js)]))


if __name__ == "__main__":
    main()
