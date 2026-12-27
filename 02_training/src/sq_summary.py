"""
sq_summary.py - зведення результатів усіх запусків у таблиці та рисунки для практичної частини.
Працює без GPU і без PyTorch.
"""
import csv
import shutil
from pathlib import Path

import numpy as np

import sq_common as C


def collect(results_dir):
    rows, missing = [], []
    for run in C.all_runs():
        f = Path(results_dir) / run / "metrics.json"
        if not f.exists():
            missing.append(run)
            continue
        m = C.load_json(f)
        cfg = C.load_json(Path(results_dir) / run / "config.json")
        cname, seed = C.parse_run(run)
        st = {s["stage"]: s for s in m["stages"]}
        r = {"run": run, "config": cname, "seed": seed, "check": C.CONFIGS[cname]["check"],
             "arch": C.ARCH_NAMES[cfg["arch"]], "mode": C.MODE_NAMES[cfg["mode"]],
             "imbalance": C.IMB_NAMES[cfg["imbalance"]], "prep": cfg["prep"],
             "val_macro_f1": m["val"]["macro_f1"], "test_macro_f1": m["test"]["macro_f1"],
             "test_accuracy": m["test"]["accuracy"],
             "test_macro_f1_ci_lo": m["test"]["bootstrap_95ci"]["macro_f1"][0],
             "test_macro_f1_ci_hi": m["test"]["bootstrap_95ci"]["macro_f1"][1],
             "test_overkill": m["test"]["quality_2class"]["overkill_rate"],
             "test_escape": m["test"]["quality_2class"]["escape_rate"],
             "test_defect_recall": m["test"]["quality_2class"]["defect_recall"],
             "test_err_category": m["test"]["errors"]["category"],
             "test_err_quality": m["test"]["errors"]["quality"]}
        for c in C.CLASSES:
            for k in ("precision", "recall", "f1"):
                r[f"test_{k}_{c}"] = m["test"]["per_class"][c][k]
            lo, hi = m["test"]["bootstrap_95ci"]["recall"][c]
            r[f"test_recall_ci_{c}"] = f"{lo:.3f}-{hi:.3f}"
        for s in ("LP", "FT", "SCRATCH"):
            r[f"{s}_epochs_run"] = st[s]["epochs_run"] if s in st else ""
            r[f"{s}_best_epoch"] = st[s]["best_epoch"] if s in st else ""
        r["train_time_min"] = round(m["train_time_s"] / 60, 2)
        r["params"] = m["model"]["params_total"]
        r["macs_M"] = round(m["model"]["macs_256"] / 1e6, 1) if m["model"]["macs_256"] else ""
        r["checkpoint_mb"] = m["model"]["checkpoint_mb"]
        r["onnx_mb"] = m["onnx"].get("size_mb", "")
        r["onnx_max_abs_diff"] = m["onnx"].get("parity_max_abs_diff", "")
        r["onnx_agreement"] = m["onnx"].get("parity_argmax_agreement", "")
        r["gpu"] = cfg["env"]["gpu"]
        r["micro_batch"] = cfg["micro_batch"]
        r["_cm_test"] = np.array(m["test"]["confusion"])
        rows.append(r)
    return rows, missing


def write_csv(rows, path):
    keys = [k for k in rows[0] if not k.startswith("_")]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in keys})


def ms(vals, pct=True, nd=1):
    """Середнє ± стандартне відхилення (вибіркове, ddof=1)."""
    v = np.array([x for x in vals if x != ""], dtype=float)
    if len(v) == 0:
        return "-"
    k = 100 if pct else 1
    sd = v.std(ddof=1) if len(v) > 1 else 0.0
    return f"{v.mean() * k:.{nd}f} ± {sd * k:.{nd}f}" + ("" if len(v) == 3 else f" (n={len(v)})")


def by_config(rows):
    g = {}
    for r in rows:
        g.setdefault(r["config"], []).append(r)
    return g


def md_table(header, body):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(x) for x in row) + " |" for row in body]
    return "\n".join(out)


def tables(rows):
    G = by_config(rows)
    col = lambda cfg, key, **kw: ms([r[key] for r in G.get(cfg, [])], **kw)
    md = ["# Зведені результати навчання",
          "",
          "Значення: середнє ± стандартне відхилення за трьома запусками (seed 42, 43, 44), у відсотках, "
          "на тестовій вибірці, якщо не зазначено інше.", ""]

    def block(title, cfgs, extra=()):
        h = ["Конфігурація", "Модель / режим / дисбаланс / обробка", "macro-F1 (val)", "macro-F1 (test)",
             "Accuracy", "Recall controller_bad", "Escape rate", "Overkill rate"] + [e[0] for e in extra]
        body = []
        for c in cfgs:
            if c not in G:
                continue
            r0 = G[c][0]
            desc = f"{r0['arch']} / {r0['mode']} / {r0['imbalance']} / {'Zero-DCE++' if r0['prep'] == 'dce' else 'без обробки'}"
            body.append([c, desc, col(c, "val_macro_f1"), col(c, "test_macro_f1"), col(c, "test_accuracy"),
                         col(c, "test_recall_controller_bad"), col(c, "test_escape"), col(c, "test_overkill")]
                        + [e[1](c) for e in extra])
        md.extend([f"## {title}", "", md_table(h, body), ""])

    ep = lambda key: (lambda c: ms([r[key] for r in G.get(c, [])], pct=False, nd=1))
    tm = lambda c: ms([r["train_time_min"] for r in G.get(c, [])], pct=False, nd=1)
    block("Перевірка 1 - перенесення навчання", ["main", "e1_lp", "e1_scratch"],
          [("Епох LP (обрана)", ep("LP_best_epoch")), ("Епох FT/з нуля (обрана)",
            lambda c: ms([r["FT_best_epoch"] or r["SCRATCH_best_epoch"] for r in G.get(c, [])], pct=False)),
           ("Час навчання, хв", tm)])
    block("Перевірка 2 - архітектури (якість)", ["main", "e2_mnv2", "e2_shufflenet", "e2_effb0", "e2_resnet18"],
          [("Час навчання, хв", tm)])
    # складність архітектур
    h = ["Модель", "Параметрів, млн", "MACs @256, млн", "ONNX, МБ", "macro-F1 (test), %",
         "Затримка на Pi 4, мс"]
    body = []
    for c in ["main", "e2_mnv2", "e2_shufflenet", "e2_effb0", "e2_resnet18"]:
        if c not in G:
            continue
        r0 = G[c][0]
        body.append([r0["arch"], f"{r0['params'] / 1e6:.2f}", r0["macs_M"], r0["onnx_mb"],
                     col(c, "test_macro_f1"), "етап розгортання"])
    md.extend(["## Перевірка 2 - складність архітектур", "", md_table(h, body), ""])
    block("Перевірка 3 - дисбаланс класів", ["e3_none", "main", "e3_oversample"])
    block("Перевірка 4 - попередня обробка Zero-DCE++", ["e4_raw", "main"])

    if "main" in G:
        h = ["Клас", "Precision", "Recall", "F1"]
        body = [[c, col("main", f"test_precision_{c}"), col("main", f"test_recall_{c}"),
                 col("main", f"test_f1_{c}")] for c in C.CLASSES]
        md.extend(["## Основна модель - метрики за класами (test)", "", md_table(h, body), ""])
        h = ["Запуск", "macro-F1 (val)", "macro-F1 (test)", "95% ДІ macro-F1 (test)"] + \
            [f"95% ДІ recall {c}" for c in C.CLASSES]
        body = [[r["run"], f"{r['val_macro_f1'] * 100:.1f}", f"{r['test_macro_f1'] * 100:.1f}",
                 f"{r['test_macro_f1_ci_lo'] * 100:.1f}-{r['test_macro_f1_ci_hi'] * 100:.1f}"] +
                [r[f"test_recall_ci_{c}"] for c in C.CLASSES] for r in G["main"]]
        md.extend(["## Основна модель - довірчі інтервали (бутстреп, 1000 повторів)", "", md_table(h, body), ""])
    return "\n".join(md)


def figures(rows, results_dir, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_dir = Path(out_dir)
    G = by_config(rows)
    made = []
    # 1. macro-F1 усіх конфігурацій
    cfgs = [c for c in C.CONFIGS if c in G]
    means = [np.mean([r["test_macro_f1"] for r in G[c]]) * 100 for c in cfgs]
    sds = [np.std([r["test_macro_f1"] for r in G[c]], ddof=1) * 100 if len(G[c]) > 1 else 0 for c in cfgs]
    colors = {"основна": "#1f77b4", "Перевірка 1": "#ff7f0e", "Перевірка 2": "#2ca02c",
              "Перевірка 3": "#9467bd", "Перевірка 4": "#8c564b"}
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.bar(range(len(cfgs)), means, yerr=sds, capsize=4,
           color=[colors[C.CONFIGS[c]["check"]] for c in cfgs])
    ax.set_xticks(range(len(cfgs)))
    ax.set_xticklabels(cfgs, rotation=30, ha="right")
    ax.set_ylabel("macro-F1 (test), %")
    lo = max(0, min(m - s for m, s in zip(means, sds)) - 10)
    ax.set_ylim(lo, 100)
    ax.grid(axis="y", alpha=0.3)
    for i, (m, s) in enumerate(zip(means, sds)):
        ax.text(i, m + s + 0.5, f"{m:.1f}", ha="center", fontsize=8)
    fig.tight_layout()
    p = out_dir / "fig_macro_f1_all.png"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    made.append(p)
    # 2. криві валідаційного macro-F1 для перевірки 1 (seed 42)
    fig, ax = plt.subplots(figsize=(8, 4))
    for c, lab in (("main", "LP-FT"), ("e1_lp", "лише LP"), ("e1_scratch", "з нуля")):
        f = Path(results_dir) / f"{c}_s42" / "history.csv"
        if not f.exists():
            continue
        h = list(csv.DictReader(open(f, encoding="utf-8")))
        ax.plot([int(x["global_epoch"]) for x in h], [float(x["val_macro_f1"]) for x in h], label=lab)
    ax.set_xlabel("епоха")
    ax.set_ylabel("macro-F1 (val)")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    p = out_dir / "fig_exp1_val_curves.png"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    made.append(p)
    # 3. сумарна матриця помилок основної моделі
    if "main" in G:
        cm = sum(r["_cm_test"] for r in G["main"])
        p = out_dir / "fig_main_confusion_test.png"
        C.plot_confusion(cm, p, f"Основна модель: матриця помилок (test, сума {len(G['main'])} запусків)")
        made.append(p)
    return made


def select_final(rows, results_dir, out_dir):
    """Фінальна модель для розгортання = запуск main з найвищим macro-F1 на ВАЛІДАЦІЙНІЙ вибірці."""
    main = [r for r in rows if r["config"] == "main"]
    if not main:
        return None
    best = max(main, key=lambda r: r["val_macro_f1"])
    src = Path(results_dir) / best["run"]
    dst = Path(out_dir) / "final_model"
    shutil.rmtree(dst, ignore_errors=True)
    dst.mkdir(parents=True)
    for n in ("model.onnx", "best_model.pt", "config.json", "metrics.json"):
        if (src / n).exists():
            shutil.copy(src / n, dst / n)
    C.save_json({"selected_run": best["run"], "rule": "max val macro-F1 серед запусків main",
                 "val_macro_f1": best["val_macro_f1"], "test_macro_f1": best["test_macro_f1"]},
                dst / "selection.json")
    return best["run"]
