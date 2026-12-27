"""
sq_enh.py - додаткова частина перевірки 4: альтернативи Zero-DCE++.

Порівнюються готові (не донавчені) моделі покращення зображень і два контрольні варіанти без нової моделі:
  sci      - SCI, ваги easy           (Ma et al., CVPR 2022; MIT)
  ruas     - RUAS, ваги upe            (Liu et al., CVPR 2021; ліцензію в репозиторії не вказано)
  mslt     - MSLT+, ваги mslt+.pth     (Zhou et al., WACV 2024; MIT) - корекція експозиції в обидва боки
  clahe    - CLAHE (OpenCV) на каналі L простору Lab - лише локальний контраст, без нейромережі
  dce_dark - Zero-DCE++ лише для темних знімків (середня яскравість < 80), решта без змін

Кожна обробка застосовується так само, як Zero-DCE++ у ML_01: довша сторона -> 256 (LANCZOS),
обробка, доповнення чорними смугами до 256x256. Класифікатор навчається за конфігурацією e4_raw
(MobileNetV3-Small, LP-FT, зважена CE), змінюється лише попередня обробка.
"""
import copy
import csv
import hashlib
import importlib.util
import json
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import sq_common as C

S = 256
DARK_THRESHOLD = 80          # поріг середньої яскравості (0-255) для dce_dark
DEV = "cuda" if torch.cuda.is_available() else "cpu"

# репозиторії авторів, зафіксовані на перевірених комітах
REPOS = {
    "SCI": ("https://github.com/vis-opt-group/SCI.git", "f6f88fd73cd614dbeee17d61a0dbde3678b7e183"),
    "RUAS": ("https://github.com/KarelZhang/RUAS.git", "f621bb19ceffbe27b2d9625bb806bc7cc60aea7b"),
    "MSLTNet": ("https://github.com/Zhou-Yijie/MSLTNet.git", "d927aec47abe83a5247bf0cab7b0ad214bf8012e"),
    "Zero-DCE_extension": ("https://github.com/Li-Chongyi/Zero-DCE_extension.git",
                           "09f202b690f82da939b8e6ec8535960ae97ad8bd"),
}

METHODS = {
    "sci":      {"title": "SCI (easy)",            "source": "SCI, CVPR 2022",       "license": "MIT"},
    "ruas":     {"title": "RUAS (upe)",            "source": "RUAS, CVPR 2021",      "license": "не вказана"},
    "mslt":     {"title": "MSLT+",                 "source": "MSLT, WACV 2024",      "license": "MIT"},
    "clahe":    {"title": "CLAHE",                 "source": "OpenCV",               "license": "Apache-2.0"},
    "dce_dark": {"title": "Zero-DCE++ (темні)",    "source": "Zero-DCE++, TPAMI",    "license": "як у Zero-DCE++"},
}

# конфігурації навчання: усе як у e4_raw, змінюється лише prep
NEW_CONFIGS = {f"e5_{m}": {"arch": "mnv3s", "mode": "lpft", "imbalance": "weighted", "prep": m,
                           "check": "Перевірка 4 (дод.)"} for m in METHODS}


def register_configs():
    C.CONFIGS.update(NEW_CONFIGS)


def new_runs():
    return [f"{c}_s{s}" for c in NEW_CONFIGS for s in C.SEEDS]


# ================================================================== дані
def unpack_dataset(data_dir, src="/content/dataset"):
    """Розпаковує dataset.zip так само, як ML_01, і повертає рядки split.csv (з полем name)."""
    src = Path(src)
    shutil.rmtree(src, ignore_errors=True)
    src.mkdir(parents=True)
    with zipfile.ZipFile(Path(data_dir) / "dataset.zip") as z:
        for m in z.infolist():
            name = Path(m.filename).name
            if m.is_dir() or "__MACOSX" in m.filename or name.startswith("._"):
                continue
            if Path(name).suffix.lower() in {".jpg", ".jpeg", ".png"}:
                (src / name).write_bytes(z.read(m))
    rows = list(csv.DictReader(open(Path(data_dir) / "split.csv", encoding="utf-8")))
    for r in rows:
        r["name"] = r["file"].replace("\\", "/").split("/")[-1]
    missing = [r["name"] for r in rows if not (src / r["name"]).exists()]
    print(f"Зображень у split.csv: {len(rows)}, немає файлів: {len(missing)}")
    assert not missing, missing[:10]
    return rows


def load_preps(prep_names, prep_zip_dir, split_csv, work_dir="/content/prep"):
    """Як sq_train.load_data, але для довільного переліку обробок.
    Повертає data[prep][subset] = (X uint8 [N,3,256,256] на GPU, y, імена)."""
    from PIL import Image
    rows = list(csv.DictReader(open(split_csv, encoding="utf-8")))
    data = {}
    for prep in prep_names:
        d = Path(work_dir) / prep
        if not d.exists() or not any(d.iterdir()):
            shutil.rmtree(d, ignore_errors=True)
            d.mkdir(parents=True)
            with zipfile.ZipFile(Path(prep_zip_dir) / f"prep_{prep}.zip") as z:
                z.extractall(d)
        data[prep] = {}
        for subset in ("train", "val", "test"):
            sel = [r for r in rows if r["subset"] == subset]
            names = [r["file"].replace("\\", "/").split("/")[-1] for r in sel]
            y = torch.tensor([C.CLASSES.index(r["class"]) for r in sel], dtype=torch.long)
            X = torch.empty((len(sel), 3, S, S), dtype=torch.uint8)
            for i, n in enumerate(names):
                im = Image.open(d / (Path(n).stem + ".png")).convert("RGB")
                X[i] = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)
            data[prep][subset] = (X.to(DEV), y.to(DEV), names)
        print(f"завантажено prep={prep}: " + ", ".join(f"{s} {len(data[prep][s][1])}" for s in ("train", "val", "test")))
    return data


# ================================================================== репозиторії та моделі
def fetch_repos(dst="/content/enh_repos"):
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for name, (url, commit) in REPOS.items():
        d = dst / name
        if not d.exists():
            subprocess.run(["git", "clone", "-q", "--depth", "1", url, str(d)], check=True)
        head = subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        if head != commit:
            subprocess.run(["git", "-C", str(d), "fetch", "-q", "--depth", "1", "origin", commit], check=True)
            subprocess.run(["git", "-C", str(d), "checkout", "-q", commit], check=True)
        print(f"{name:<20} {commit[:10]}  OK")
    return dst


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _load_sd(p):
    try:
        return torch.load(p, map_location="cpu", weights_only=True)
    except TypeError:                                   # дуже старий torch без weights_only
        return torch.load(p, map_location="cpu")


def _import_file(mod_name, path, extra_path=None):
    """Імпорт файлу моделі з репозиторію авторів; тека репозиторію додається до sys.path лише на час імпорту,
    щоб її модулі (model, utils, dataset ...) не перекривали інші."""
    if extra_path:
        sys.path.insert(0, str(extra_path))
    try:
        spec = importlib.util.spec_from_file_location(mod_name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        if extra_path:
            sys.path.remove(str(extra_path))
    return mod


class SCIEnhance(nn.Module):
    """EnhanceNetwork(layers=1, channels=3) з SCI/CVPR/model.py (MIT, Tengyu Ma) - лише частина,
    що працює під час інференсу (як Finetunemodel авторів). Скопійовано, щоб не тягнути loss.py."""

    def __init__(self, layers=1, channels=3):
        super().__init__()
        self.in_conv = nn.Sequential(nn.Conv2d(3, channels, 3, 1, 1), nn.ReLU())
        self.conv = nn.Sequential(nn.Conv2d(channels, channels, 3, 1, 1), nn.BatchNorm2d(channels), nn.ReLU())
        self.blocks = nn.ModuleList([self.conv for _ in range(layers)])
        self.out_conv = nn.Sequential(nn.Conv2d(channels, 3, 3, 1, 1), nn.Sigmoid())

    def forward(self, x):
        fea = self.in_conv(x)
        for conv in self.blocks:
            fea = fea + conv(fea)
        illu = torch.clamp(self.out_conv(fea) + x, 0.0001, 1)
        return torch.clamp(x / illu, 0, 1)             # r = input / i, як у Finetunemodel.forward


class RUASEnhance(nn.Module):
    """Лише мережа освітлення RUAS (3 блоки IEM). Для ваг upe автори зберігають u_list[-2],
    тобто вихід останнього IEM до шумоподавлення - те саме повертає ця обгортка."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        u_list, _ = self.net(x)
        return u_list[-1].clamp(0, 1)


class MSLTEnhance(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x).clamp(0, 1)


class DCEEnhance(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        y, _ = self.net(x)
        return y.clamp(0, 1)


def build_enhancers(repo_dir):
    """Повертає (enh, meta): enh[name] - nn.Module на DEV (вхід/вихід float 0..1), meta - джерела й SHA-256 ваг."""
    repo_dir = Path(repo_dir)
    enh, meta = {}, {}

    # SCI
    w = repo_dir / "SCI/CVPR/weights/easy.pt"
    sd = _load_sd(w)
    m = SCIEnhance()
    m.load_state_dict({k[len("enhance."):]: v for k, v in sd.items() if k.startswith("enhance.")}, strict=True)
    enh["sci"] = m
    meta["sci"] = {"repo": REPOS["SCI"][0], "commit": REPOS["SCI"][1], "weights": "CVPR/weights/easy.pt",
                   "weights_sha256": sha256(w)}

    # RUAS
    rd = repo_dir / "RUAS"
    rm = _import_file("ruas_model", rd / "model.py", extra_path=rd)
    net = rm.EnhanceNetwork(iteratioin=3, channel=3, genotype=rm.genotypes.IEM)
    w = rd / "ckpt/upe.pt"
    sd = _load_sd(w)
    net.load_state_dict({k[len("enhance_net."):]: v for k, v in sd.items() if k.startswith("enhance_net.")}, strict=True)
    enh["ruas"] = RUASEnhance(net)
    meta["ruas"] = {"repo": REPOS["RUAS"][0], "commit": REPOS["RUAS"][1], "weights": "ckpt/upe.pt",
                    "weights_sha256": sha256(w), "output": "u_list[-2] (без шумоподавлення), як у test.py для upe"}

    # MSLT+ (конструктор авторів сам переносить частини мережі на GPU)
    md = repo_dir / "MSLTNet"
    sys.path.insert(0, str(md))
    try:
        from pyramid_structure.Omi_LP import MSLT
    finally:
        sys.path.remove(str(md))
    net = MSLT()
    w = md / "pretrained_model/mslt+.pth"
    net.load_state_dict(_load_sd(w), strict=True)
    enh["mslt"] = MSLTEnhance(net)
    meta["mslt"] = {"repo": REPOS["MSLTNet"][0], "commit": REPOS["MSLTNet"][1], "weights": "pretrained_model/mslt+.pth",
                    "weights_sha256": sha256(w)}

    # Zero-DCE++ (для dce_dark) - ті самі ваги й scale_factor, що в ML_01
    zd = repo_dir / "Zero-DCE_extension/Zero-DCE++"
    zm = _import_file("zerodce_model_enh", zd / "model.py")
    w = zd / "snapshots_Zero_DCE++/Epoch99.pth"
    net = zm.enhance_net_nopool(1)
    net.load_state_dict(_load_sd(w), strict=True)
    enh["dce_dark"] = DCEEnhance(net)
    meta["dce_dark"] = {"repo": REPOS["Zero-DCE_extension"][0], "commit": REPOS["Zero-DCE_extension"][1],
                        "weights": "Zero-DCE++/snapshots_Zero_DCE++/Epoch99.pth", "weights_sha256": sha256(w),
                        "scale_factor": 1, "dark_threshold": DARK_THRESHOLD}
    # для довідки (виправлення тексту роботи): Zero-DCE++ з внутрішнім зменшенням у 4 рази
    net4 = zm.enhance_net_nopool(4)
    net4.load_state_dict(_load_sd(w), strict=True)
    enh["_dce_s4"] = DCEEnhance(net4)

    for k in enh:
        enh[k] = enh[k].to(DEV).eval()
        for p in enh[k].parameters():
            p.requires_grad = False
    meta["clahe"] = {"library": "OpenCV", "clipLimit": 2.0, "tileGridSize": [8, 8], "channel": "L (Lab)"}
    return enh, meta


def clahe_rgb(a, clip=2.0, tiles=8):
    """a: uint8 HxWx3 RGB -> uint8 HxWx3 RGB; CLAHE лише на яскравості (L у Lab), колір не змінюється."""
    import cv2
    lab = cv2.cvtColor(a, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


# ================================================================== складність і швидкість
def complexity_table(enh, n_cpu_runs=20):
    """Параметри, MACs для 1x3x256x256 (лише згортки/матричні операції - так само рахуються MACs класифікатора)
    і медіанний час на CPU Colab (лише для порівняння між собою; затримка на Raspberry Pi вимірюється окремо)."""
    from torch.utils.flop_counter import FlopCounterMode
    rows = {}
    x_cpu = torch.rand(1, 3, S, S)
    for name, m in list(enh.items()) + [("clahe", None)]:
        r = {}
        if m is not None:
            r["params"] = int(sum(p.numel() for p in m.parameters()))
            with FlopCounterMode(display=False) as fc, torch.no_grad():
                m(x_cpu.to(DEV))
            r["macs_256"] = int(fc.get_total_flops() // 2)
            mc = copy.deepcopy(m).cpu().eval()
            fn = lambda: mc(x_cpu)
        else:
            r["params"], r["macs_256"] = 0, None
            a = (x_cpu[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            fn = lambda: clahe_rgb(a)
        ts = []
        with torch.no_grad():
            for i in range(n_cpu_runs + 3):
                t0 = time.perf_counter(); fn(); t = time.perf_counter() - t0
                if i >= 3:
                    ts.append(t)
        r["cpu_ms_colab"] = round(1000 * float(np.median(ts)), 2)
        rows[name] = r
    return rows


# ================================================================== обробка датасету
def letterbox(im):
    from PIL import Image
    canvas = Image.new("RGB", (S, S), (0, 0, 0))
    canvas.paste(im, ((S - im.width) // 2, (S - im.height) // 2))
    return canvas


def luma(a):
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def process_all(rows, src, enh, out="/content/prep", methods=None):
    """Обробляє всі зображення кожним методом; результат - out/<метод>/<stem>.png і статистики."""
    from PIL import Image, ImageOps
    methods = methods or list(METHODS)
    out = Path(out)
    for m in methods:
        shutil.rmtree(out / m, ignore_errors=True)
        (out / m).mkdir(parents=True)
    stats = []
    t0 = time.time()
    with torch.no_grad():
        for i, r in enumerate(rows):
            im = ImageOps.exif_transpose(Image.open(Path(src) / r["name"])).convert("RGB")
            w, h = im.size
            k = S / max(w, h)
            im = im.resize((max(1, round(w * k)), max(1, round(h * k))), Image.LANCZOS)
            a_raw = np.asarray(im)
            L = luma(a_raw)
            st = {"file": r["name"], "class": r["class"], "subset": r["subset"],
                  "luma_raw": float(L.mean()), "contrast_raw": float(L.std()), "sat_raw": float((L >= 250).mean())}
            x = torch.from_numpy(a_raw.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(DEV)
            for m in methods:
                if m == "clahe":
                    a = clahe_rgb(a_raw)
                elif m == "dce_dark" and st["luma_raw"] >= DARK_THRESHOLD:
                    a = a_raw
                else:
                    y = enh[m](x)
                    a = (y[0].permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)
                assert a.shape == a_raw.shape, (m, a.shape, a_raw.shape)
                L2 = luma(a)
                st[f"luma_{m}"] = float(L2.mean())
                st[f"contrast_{m}"] = float(L2.std())
                st[f"sat_{m}"] = float((L2 >= 250).mean())
                letterbox(Image.fromarray(a)).save(out / m / f"{Path(r['name']).stem}.png")
            st["dce_dark_applied"] = int(st["luma_raw"] < DARK_THRESHOLD)
            stats.append(st)
            if (i + 1) % 500 == 0:
                print(f"{i + 1}/{len(rows)} ({time.time() - t0:.0f} c)")
    print(f"Готово: {len(stats)} зображень за {time.time() - t0:.0f} c")
    return stats


def print_stats(stats, methods=None):
    methods = methods or list(METHODS)
    print(f"{'обробка':<22}{'яскравість':>12}{'контраст (std)':>16}{'пересвіт, %':>13}")
    for m in ["raw"] + methods:
        print(f"{('без обробки' if m == 'raw' else METHODS[m]['title']):<22}"
              f"{np.mean([s[f'luma_{m}'] for s in stats]):>12.1f}"
              f"{np.mean([s[f'contrast_{m}'] for s in stats]):>16.1f}"
              f"{100 * np.mean([s[f'sat_{m}'] for s in stats]):>13.2f}")
    print(f"\ndce_dark: Zero-DCE++ застосовано до {sum(s['dce_dark_applied'] for s in stats)} з {len(stats)} зображень "
          f"({100 * np.mean([s['dce_dark_applied'] for s in stats]):.1f} %)")


def example_sheet(rows, prep_dir, path, methods=None, seed=0):
    """Аркуш: 6 рядків (по одному зображенню кожного класу) x (оригінал + кожен метод)."""
    import random
    from PIL import Image, ImageDraw
    methods = methods or list(METHODS)
    cols = ["raw"] + methods
    random.seed(seed)
    pick = [random.choice([r for r in rows if r["class"] == c and r["subset"] == "train"]) for c in C.CLASSES]
    cell = 230
    sheet = Image.new("RGB", (len(cols) * cell, len(pick) * (cell + 20) + 20), "white")
    dr = ImageDraw.Draw(sheet)
    for j, m in enumerate(cols):
        dr.text((j * cell + 4, 4), "original" if m == "raw" else m, fill="black")
    for i, r in enumerate(pick):
        stem = Path(r["name"]).stem
        dr.text((4, 20 + i * (cell + 20)), r["class"], fill="black")
        for j, m in enumerate(cols):
            im = Image.open(Path(prep_dir) / m / f"{stem}.png").resize((cell - 4, cell - 4))
            sheet.paste(im, (j * cell + 2, 20 + i * (cell + 20) + 16))
    sheet.save(path)
    return path


def save_preps(prep_dir, prep_out, stats, meta, complexity, methods=None):
    methods = methods or list(METHODS)
    prep_out = Path(prep_out)
    for m in methods:
        arch = shutil.make_archive(f"/content/prep_{m}", "zip", root_dir=Path(prep_dir) / m)
        shutil.copy(arch, prep_out / f"prep_{m}.zip")
        print("збережено:", prep_out / f"prep_{m}.zip", round(Path(arch).stat().st_size / 2 ** 20, 1), "МБ")
    with open(prep_out / "prep_enh_stats.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(stats[0]))
        w.writeheader()
        w.writerows(stats)
    info = {"images": len(stats), "size": S, "methods": {m: {**METHODS[m], **meta.get(m, {})} for m in methods},
            "complexity_256": complexity, "resize": "longer side -> 256, PIL LANCZOS, method, pad to 256x256 black",
            "device": DEV, "python": platform.python_version(), "torch": torch.__version__}
    C.save_json(info, prep_out / "prep_enh_info.json")
    print("збережено: prep_enh_stats.csv, prep_enh_info.json")


# ================================================================== зведення
def _collect(root, cfg):
    out = []
    for s in C.SEEDS:
        p = Path(root) / f"{cfg}_s{s}" / "metrics.json"
        if p.exists():
            out.append(C.load_json(p))
    return out


def summary(results_root, enh_root, out_dir, min_gain=0.01, ref_root=None):
    """Таблиця: e4_raw (еталон), main (Zero-DCE++) і нові конфігурації. Рішення - лише за val:
    конфігурація є кандидатом на заміну, якщо її середній val macro-F1 вищий за e4_raw щонайменше на min_gain.
    ref_root - тека з повторно навченим e4_raw (якщо перевірка відтворюваності не пройшла)."""
    rows = [("e4_raw", "без обробки (e4_raw)", ref_root or results_root), ("main", "Zero-DCE++ (main)", results_root)]
    rows += [(c, f"{METHODS[c[3:]]['title']} ({c})", enh_root) for c in NEW_CONFIGS]
    ref = None
    table = []
    hdr = (f"{'обробка':<35}{'n':>2}{'val macro-F1':>15}{'test macro-F1':>15}{'R contr_bad':>14}"
           f"{'повн. деф.':>14}{'escape':>13}{'overkill':>13}{'Δval':>7}  рішення")
    print(hdr)
    print("-" * len(hdr))

    def ms(v):
        v = 100 * np.asarray(v)
        return f"{v.mean():.1f} ± {v.std(ddof=1) if len(v) > 1 else 0:.1f}"

    for cfg, title, root in rows:
        ms_ = _collect(root, cfg)
        if not ms_:
            print(f"{title:<35} - немає завершених запусків")
            continue
        val = [m["val"]["macro_f1"] for m in ms_]
        test = [m["test"]["macro_f1"] for m in ms_]
        rcb = [m["test"]["per_class"]["controller_bad"]["recall"] for m in ms_]
        dr = [m["test"]["quality_2class"]["defect_recall"] for m in ms_]
        esc = [m["test"]["quality_2class"]["escape_rate"] for m in ms_]
        ovk = [m["test"]["quality_2class"]["overkill_rate"] for m in ms_]
        if cfg == "e4_raw":
            ref = float(np.mean(val))
        d = float(np.mean(val)) - ref if ref is not None else float("nan")
        if cfg == "e4_raw":
            dec = "еталон"
        elif len(ms_) < len(C.SEEDS):
            dec = "не всі seed"
        else:
            dec = "КАНДИДАТ на заміну" if d >= min_gain else "не покращує"
        print(f"{title:<35}{len(ms_):>2}{ms(val):>15}{ms(test):>15}{ms(rcb):>14}{ms(dr):>14}{ms(esc):>13}{ms(ovk):>13}"
              f"{100 * d:>+7.1f}  {dec}")
        table.append({"config": cfg, "title": title, "n": len(ms_), "val_macro_f1": val, "test_macro_f1": test,
                      "recall_controller_bad": rcb, "defect_recall": dr, "escape_rate": esc, "overkill_rate": ovk,
                      "delta_val_vs_raw": d, "decision": dec})
    print(f"\nПравило (зафіксоване до запуску): кандидат, якщо середній val macro-F1 > e4_raw щонайменше на "
          f"{100 * min_gain:.0f} в. п.; тестова вибірка лише звітується.")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    C.save_json(table, Path(out_dir) / "enh_summary.json")
    with open(Path(out_dir) / "enh_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["config", "title", "n", "val_mean", "val_std", "test_mean", "test_std", "recall_controller_bad",
                    "defect_recall", "escape_rate", "overkill_rate", "delta_val_vs_raw", "decision"])
        for t in table:
            sd = lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
            w.writerow([t["config"], t["title"], t["n"], np.mean(t["val_macro_f1"]), sd(t["val_macro_f1"]),
                        np.mean(t["test_macro_f1"]), sd(t["test_macro_f1"]), np.mean(t["recall_controller_bad"]),
                        np.mean(t["defect_recall"]), np.mean(t["escape_rate"]), np.mean(t["overkill_rate"]),
                        t["delta_val_vs_raw"], t["decision"]])
    print("збережено:", Path(out_dir) / "enh_summary.csv")
    return table
