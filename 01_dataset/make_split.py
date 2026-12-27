#!/usr/bin/env python3
"""
Поділ датасету паяних з'єднань на train / val / test без витоку даних.

Два кроки:
  1) python make_split.py find  --data DATASET_DIR
       шукає точні дублікати (MD5), майже-дублікати (pHash) і, якщо встановлено
       torch + torchvision, найбільш схожі пари за ознаками CNN.
       Результат: pairs.csv (список пар) і review/pairs_XXX.jpg (аркуші для перегляду).
       Відкрий аркуші, для пар з ОДНОГО оригінального фото / ОДНОГО дрона
       впиши 1 у стовпчик same файлу pairs.csv (для явних дублікатів це вже зроблено).
  2) python make_split.py split --data DATASET_DIR
       об'єднує пари з same=1 у групи і виконує стратифікований груповий поділ
       60/20/20. Результат: split.csv (file, class, group_id, subset) і звіт у консолі.

Клас визначається з імені файлу: controller_good_006.jpg -> controller_good
(або з назви батьківської теки, якщо ім'я не відповідає шаблону).
Потрібно: numpy, pillow, scipy, scikit-learn; опційно torch, torchvision.
"""
import argparse
import csv
import hashlib
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.fft import dct

CLASSES = ["controller_good", "controller_bad", "motors_good",
           "motors_bad", "power_good", "power_bad"]
EXT = {".jpg", ".jpeg", ".png"}
NAME_RE = re.compile(r"^(controller|motors|power)_(good|bad)_", re.I)


# ----------------------------------------------------------------- helpers
def list_images(root: Path):
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in EXT)
    items = []
    for p in files:
        m = NAME_RE.match(p.name)
        if m:
            cls = f"{m.group(1).lower()}_{m.group(2).lower()}"
        else:  # fallback: .../motors/bad/xxx.jpg  or  .../motors_bad/xxx.jpg
            parts = [s.lower() for s in p.parts[-3:-1]]
            cand = "_".join(parts)
            cls = cand if cand in CLASSES else parts[-1]
        if cls not in CLASSES:
            sys.exit(f"Не вдалося визначити клас для {p}")
        items.append((p, cls))
    if not items:
        sys.exit(f"У {root} не знайдено зображень")
    return items


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def phash(img: Image.Image) -> np.ndarray:
    """Перцептивний хеш (64 біти): DCT від 32x32 у відтінках сірого."""
    g = np.asarray(img.convert("L").resize((32, 32), Image.LANCZOS), dtype=np.float64)
    d = dct(dct(g, axis=0, norm="ortho"), axis=1, norm="ortho")[:8, :8]
    return (d > np.median(d)).flatten()


def cnn_embeddings(paths):
    """Вектори ознак з MobileNetV3-Small (ImageNet). Повертає None, якщо torch відсутній."""
    try:
        import torch
        from torchvision import models
    except ImportError:
        print("  torch/torchvision не знайдено — крок CNN-схожості пропущено")
        return None
    weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
    net = models.mobilenet_v3_small(weights=weights).eval()
    tf = weights.transforms()
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), 64):
            batch = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[i:i + 64]])
            f = net.avgpool(net.features(batch)).flatten(1)
            out.append(torch.nn.functional.normalize(f, dim=1).numpy())
    return np.concatenate(out)


def review_sheets(pairs, out_dir: Path, per_sheet=12, thumb=200):
    """Аркуші для перегляду: по 2 пари в рядку, номер пари = pair_id у pairs.csv."""
    from PIL import ImageFont
    try:
        font = ImageFont.load_default(size=18)
    except TypeError:  # старі версії Pillow
        font = ImageFont.load_default()
    out_dir.mkdir(exist_ok=True)
    for old in out_dir.glob("pairs_*.jpg"):
        old.unlink()
    cell_w, cell_h = 2 * thumb + 30, thumb + 40
    for s in range(0, len(pairs), per_sheet):
        chunk = pairs[s:s + per_sheet]
        rows = (len(chunk) + 1) // 2
        sheet = Image.new("RGB", (2 * cell_w + 40, rows * cell_h + 10), "white")
        dr = ImageDraw.Draw(sheet)
        for n, pr in enumerate(chunk):
            x0, y0 = 10 + (n % 2) * (cell_w + 20), 5 + (n // 2) * cell_h
            dr.rectangle([x0 - 4, y0, x0 + cell_w - 6, y0 + cell_h - 6], outline="#cccccc")
            dr.text((x0 + 4, y0 + 4), f"#{pr['pair_id']}   {pr['method']} = {pr['score']}",
                    fill="black", font=font)
            for c, key in enumerate(("file_a", "file_b")):
                im = ImageOps.contain(Image.open(pr[key]).convert("RGB"), (thumb, thumb - 10))
                sheet.paste(im, (x0 + c * (thumb + 20), y0 + 32))
        sheet.save(out_dir / f"pairs_{s // per_sheet + 1:03d}.jpg", quality=88)


# ----------------------------------------------------------------- step 1
def cmd_find(a):
    root = Path(a.data)
    items = list_images(root)
    paths = [p for p, _ in items]
    print(f"Знайдено {len(paths)} зображень")

    pairs, seen = [], set()

    def add(i, j, method, score, same):
        key = (min(i, j), max(i, j))
        if key in seen:
            return
        seen.add(key)
        pairs.append({"file_a": str(paths[key[0]]), "file_b": str(paths[key[1]]),
                      "method": method, "score": score, "same": same})

    # 1a. точні дублікати
    by_hash = {}
    for i, p in enumerate(paths):
        by_hash.setdefault(md5(p), []).append(i)
    cls_of = {i: c for i, (_, c) in enumerate(items)}
    for idx in by_hash.values():
        if len(idx) > 1:
            names = ", ".join(paths[i].name for i in idx)
            tag = "КОНФЛІКТ МІТОК" if len({cls_of[i] for i in idx}) > 1 else "точний дублікат"
            print(f"  {tag}: {names} — варто залишити лише один файл")
        for j in idx[1:]:
            add(idx[0], j, "md5", 0, 1)

    # 1b. майже-дублікати (pHash, відстань Геммінга)
    H = np.stack([phash(Image.open(p)) for p in paths])
    close = []
    for i in range(len(paths) - 1):
        d = (H[i] != H[i + 1:]).sum(1)
        for j in np.where(d <= a.phash_review)[0]:
            close.append((int(d[j]), i, i + 1 + int(j)))
    for d, i, j in sorted(close):
        add(i, j, "phash", d, 1 if d <= a.phash_auto else "")

    # 1c. схожі сцени за ознаками CNN (найбільш схожі пари, для ручного перегляду)
    E = cnn_embeddings(paths)
    if E is not None:
        sim = E @ E.T
        np.fill_diagonal(sim, -1)
        iu = np.triu_indices(len(paths), k=1)
        s_up = sim[iu]
        for k in np.argsort(-s_up)[:a.cnn_top]:
            add(int(iu[0][k]), int(iu[1][k]), "cnn", round(float(s_up[k]), 3), "")

    for n, pr in enumerate(pairs, 1):
        pr["pair_id"] = n
    with open(a.pairs, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["pair_id", "file_a", "file_b", "method", "score", "same"])
        w.writeheader()
        w.writerows(pairs)
    review_sheets(pairs, Path(a.review))
    auto = sum(1 for p in pairs if p["same"] == 1)
    print(f"Пар для перегляду: {len(pairs)} (автоматично позначено як дублікати: {auto})")
    print(f"Файл пар: {a.pairs}; аркуші: {a.review}/pairs_*.jpg")


# ----------------------------------------------------------------- step 2
def cmd_split(a):
    from sklearn.model_selection import StratifiedGroupKFold

    items = list_images(Path(a.data))
    paths = [str(p) for p, _ in items]
    y = np.array([CLASSES.index(c) for _, c in items])
    idx = {p: i for i, p in enumerate(paths)}

    parent = list(range(len(paths)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    n_links = 0
    if Path(a.pairs).exists():
        with open(a.pairs, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if str(r["same"]).strip() == "1" and r["file_a"] in idx and r["file_b"] in idx:
                    parent[find(idx[r["file_a"]])] = find(idx[r["file_b"]])
                    n_links += 1
    else:
        print("УВАГА: pairs.csv не знайдено — кожне зображення вважається окремою групою")
    groups = np.array([find(i) for i in range(len(paths))])
    print(f"Зв'язків same=1: {n_links}; груп: {len(set(groups))} (з {len(paths)} зображень)")

    subset = np.empty(len(paths), dtype=object)
    # 20 % -> test
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=a.seed)
    rest, test = next(sgkf.split(np.zeros(len(y)), y, groups))
    subset[test] = "test"
    # 25 % від решти (= 20 % усього) -> val
    sgkf2 = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=a.seed)
    tr, va = next(sgkf2.split(np.zeros(len(rest)), y[rest], groups[rest]))
    subset[rest[tr]] = "train"
    subset[rest[va]] = "val"

    # контроль: жодна група не потрапила у дві вибірки
    for g in set(groups):
        assert len(set(subset[groups == g])) == 1, "група розірвана між вибірками"

    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "class", "group_id", "subset"])
        for p, (_, c), g, s in zip(paths, items, groups, subset):
            w.writerow([p, c, int(g), s])

    print(f"\n{'клас':<17}{'train':>7}{'val':>7}{'test':>7}{'разом':>8}")
    for k, c in enumerate(CLASSES):
        m = y == k
        row = [int(((subset == s) & m).sum()) for s in ("train", "val", "test")]
        print(f"{c:<17}{row[0]:>7}{row[1]:>7}{row[2]:>7}{int(m.sum()):>8}")
    tot = [int((subset == s).sum()) for s in ("train", "val", "test")]
    print(f"{'разом':<17}{tot[0]:>7}{tot[1]:>7}{tot[2]:>7}{len(y):>8}")
    print(f"частки: {', '.join(f'{t / len(y):.1%}' for t in tot)}")
    print(f"\nЗбережено: {a.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("find")
    f.add_argument("--data", required=True)
    f.add_argument("--pairs", default="pairs.csv")
    f.add_argument("--review", default="review")
    f.add_argument("--phash-auto", type=int, default=4, help="відстань pHash, за якої пара = дублікат")
    f.add_argument("--phash-review", type=int, default=12, help="макс. відстань pHash для перегляду")
    f.add_argument("--cnn-top", type=int, default=150, help="скільки найбільш схожих CNN-пар показати")
    s = sub.add_parser("split")
    s.add_argument("--data", required=True)
    s.add_argument("--pairs", default="pairs.csv")
    s.add_argument("--out", default="split.csv")
    s.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    cmd_find(a) if a.cmd == "find" else cmd_split(a)


if __name__ == "__main__":
    main()
