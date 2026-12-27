"""
sq_common.py - спільні константи, конфігурації запусків, метрики та графіки.
Не потребує PyTorch: використовується і блокнотом навчання (02), і блокнотом зведення (03).
"""
import json
from pathlib import Path

import numpy as np

CLASSES = ["controller_good", "controller_bad", "motors_good",
           "motors_bad", "power_good", "power_bad"]
K = len(CLASSES)
SEEDS = [42, 43, 44]

# Протокол навчання (таблиця 7 розділу «Вибір методу навчання»)
PROTOCOL = {
    "img_size": 256,
    "batch_size": 128,
    "optimizer": "AdamW",
    "betas": [0.9, 0.999],
    "weight_decay": 1e-4,
    "lp_lr": 1e-3, "lp_max_epochs": 30, "lp_patience": 5,
    "ft_lr": 5e-4, "ft_min_lr": 1e-6, "ft_epochs": 100, "ft_patience": 15, "ft_bn_frozen": False,
    "scratch_lr": 1e-3, "scratch_min_lr": 1e-6, "scratch_epochs": 150, "scratch_patience": 15,
    "aug": {"hflip_p": 0.5, "vflip_p": 0.5, "rotate_deg": 15, "scale": [0.9, 1.1],
            "translate": 0.05, "brightness": 0.2, "contrast": 0.2,
            "saturation": 0.2, "hue": 0.02},
    "imagenet_mean": [0.485, 0.456, 0.406],
    "imagenet_std": [0.229, 0.224, 0.225],
    "bootstrap_n": 1000,
}

# Конфігурації: в кожній контрольній змінено рівно один параметр відносно main
CONFIGS = {
    "main":          {"arch": "mnv3s",      "mode": "lpft",    "imbalance": "weighted",   "prep": "dce", "check": "основна"},
    "e1_lp":         {"arch": "mnv3s",      "mode": "lp",      "imbalance": "weighted",   "prep": "dce", "check": "Перевірка 1"},
    "e1_scratch":    {"arch": "mnv3s",      "mode": "scratch", "imbalance": "weighted",   "prep": "dce", "check": "Перевірка 1"},
    "e3_none":       {"arch": "mnv3s",      "mode": "lpft",    "imbalance": "none",       "prep": "dce", "check": "Перевірка 3"},
    "e3_oversample": {"arch": "mnv3s",      "mode": "lpft",    "imbalance": "oversample", "prep": "dce", "check": "Перевірка 3"},
    "e4_raw":        {"arch": "mnv3s",      "mode": "lpft",    "imbalance": "weighted",   "prep": "raw", "check": "Перевірка 4"},
    "e2_mnv2":       {"arch": "mnv2",       "mode": "lpft",    "imbalance": "weighted",   "prep": "dce", "check": "Перевірка 2"},
    "e2_shufflenet": {"arch": "shufflenet", "mode": "lpft",    "imbalance": "weighted",   "prep": "dce", "check": "Перевірка 2"},
    "e2_effb0":      {"arch": "effb0",      "mode": "lpft",    "imbalance": "weighted",   "prep": "dce", "check": "Перевірка 2"},
    "e2_resnet18":   {"arch": "resnet18",   "mode": "lpft",    "imbalance": "weighted",   "prep": "dce", "check": "Перевірка 2"},
}
ARCH_NAMES = {"mnv3s": "MobileNetV3-Small", "mnv2": "MobileNetV2", "shufflenet": "ShuffleNetV2 x1.0",
              "effb0": "EfficientNet-B0", "resnet18": "ResNet18"}
MODE_NAMES = {"lpft": "LP-FT", "lp": "лише LP", "scratch": "з нуля"}
IMB_NAMES = {"weighted": "зважена CE", "none": "без компенсації", "oversample": "надвибірка"}


def all_runs():
    """Усі 30 запусків у рекомендованому порядку: спершу main, далі решта."""
    return [f"{c}_s{s}" for c in CONFIGS for s in SEEDS]


def parse_run(run):
    cfg, s = run.rsplit("_s", 1)
    return cfg, int(s)


def class_weights(y_train):
    """w_c = N / (K * n_c), формула (2) розділу."""
    n = np.bincount(y_train, minlength=K)
    return len(y_train) / (K * n)


# ------------------------------------------------------------------ метрики
def _prf_from_cm(cm):
    tp = np.diag(cm).astype(float)
    col = cm.sum(0).astype(float)
    row = cm.sum(1).astype(float)
    P = np.divide(tp, col, out=np.zeros_like(tp), where=col > 0)
    R = np.divide(tp, row, out=np.zeros_like(tp), where=row > 0)
    F = np.divide(2 * P * R, P + R, out=np.zeros_like(tp), where=(P + R) > 0)
    return P, R, F, row


def confusion(y, p):
    y = np.asarray(y); p = np.asarray(p)
    return np.bincount(y * K + p, minlength=K * K).reshape(K, K)


def compute_metrics(y, p):
    """Усі метрики розділу «Метрики оцінювання» для одного набору прогнозів."""
    y = np.asarray(y); p = np.asarray(p)
    cm = confusion(y, p)
    P, R, F, S = _prf_from_cm(cm)
    n = len(y)
    bad = np.array([c.endswith("_bad") for c in CLASSES])
    cat = np.array([c.split("_")[0] for c in CLASSES])
    yt, yp = bad[y], bad[p]
    tp = int((yt & yp).sum()); fp = int((~yt & yp).sum())
    fn = int((yt & ~yp).sum()); tn = int((~yt & ~yp).sum())
    err_cat = int(sum(cm[i, j] for i in range(K) for j in range(K) if i != j and cat[i] != cat[j]))
    err_qual = int(sum(cm[i, j] for i in range(K) for j in range(K) if i != j and cat[i] == cat[j]))
    return {
        "n": n,
        "accuracy": float((y == p).mean()),
        "macro_f1": float(F.mean()),
        "per_class": {c: {"precision": float(P[k]), "recall": float(R[k]),
                          "f1": float(F[k]), "support": int(S[k])} for k, c in enumerate(CLASSES)},
        "confusion": cm.tolist(),
        "quality_2class": {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                           "overkill_rate": fp / n, "escape_rate": fn / n,
                           "defect_recall": tp / (tp + fn) if tp + fn else 0.0,
                           "defect_precision": tp / (tp + fp) if tp + fp else 0.0},
        "errors": {"total": int(n - np.trace(cm)), "category": err_cat, "quality": err_qual},
    }


def bootstrap_ci(y, p, n_boot=1000, seed=0):
    """95 % довірчі інтервали (перцентильний бутстреп) для macro-F1 і повноти кожного класу."""
    y = np.asarray(y); p = np.asarray(p)
    rng = np.random.default_rng(seed)
    n = len(y)
    mf, rec = np.empty(n_boot), np.empty((n_boot, K))
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        cm = confusion(y[idx], p[idx])
        _, R, F, S = _prf_from_cm(cm)
        mf[b] = F.mean()
        rec[b] = np.where(S > 0, R, np.nan)
    lo, hi = np.percentile(mf, [2.5, 97.5])
    out = {"n_boot": n_boot, "seed": seed, "macro_f1": [float(lo), float(hi)], "recall": {}}
    for k, c in enumerate(CLASSES):
        l, h = np.nanpercentile(rec[:, k], [2.5, 97.5])
        out["recall"][c] = [float(l), float(h)]
    return out


# ------------------------------------------------------------------ графіки
def plot_curves(hist, path, title=""):
    """hist: список словників з history.csv. Ліворуч - втрати, праворуч - macro-F1 і точність."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ge = [h["global_epoch"] for h in hist]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ge, [h["train_loss"] for h in hist], label="train loss")
    ax[0].plot(ge, [h["val_loss"] for h in hist], label="val loss")
    ax[1].plot(ge, [h["val_macro_f1"] for h in hist], label="val macro-F1")
    ax[1].plot(ge, [h["val_acc"] for h in hist], label="val accuracy", alpha=0.6)
    stages = [h["stage"] for h in hist]
    for i in range(1, len(stages)):
        if stages[i] != stages[i - 1]:
            for a in ax:
                a.axvline(ge[i] - 0.5, color="grey", ls="--", lw=1)
    best = [h for h in hist if h.get("is_best_final")]
    if best:
        b = best[0]
        ax[1].scatter([b["global_epoch"]], [b["val_macro_f1"]], color="red", zorder=5,
                      label=f"обрана епоха {b['global_epoch']}")
    ax[0].set_xlabel("епоха"); ax[1].set_xlabel("епоха")
    ax[0].set_ylabel("втрата"); ax[1].set_ylabel("значення")
    ax[1].set_ylim(0, 1.02)
    for a in ax:
        a.grid(alpha=0.3); a.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(cm, path, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.asarray(cm)
    rown = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
    for a, M, fmt, t in ((ax[0], cm, "d", "кількість"), (ax[1], rown, ".2f", "частка за рядком")):
        a.imshow(rown, cmap="Blues", vmin=0, vmax=1)
        for i in range(K):
            for j in range(K):
                v = M[i, j]
                a.text(j, i, format(v, fmt), ha="center", va="center", fontsize=9,
                       color="white" if rown[i, j] > 0.6 else "black")
        a.set_xticks(range(K)); a.set_yticks(range(K))
        a.set_xticklabels(CLASSES, rotation=40, ha="right"); a.set_yticklabels(CLASSES)
        a.set_xlabel("прогноз"); a.set_ylabel("істинний клас"); a.set_title(t)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
