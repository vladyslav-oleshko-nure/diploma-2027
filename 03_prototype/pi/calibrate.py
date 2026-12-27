"""
calibrate.py - тестовий знімок для розміщення прототипу.
Створює: повний кадр з рамкою ділянки обрізання, саму ділянку і те, що побачить модель (256×256).
Запуск на Pi:  ~/qc/venv/bin/python ~/qc/scripts/calibrate.py [--size 1450]
"""
import argparse
import json

from PIL import Image, ImageDraw, ImageFont

import common as C


def main():
    cfg = C.load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=cfg["crop_px"], help="сторона ділянки обрізання, пікселів")
    ap.add_argument("--af", action="store_true", help="один цикл автофокусу і оцінка відстані до предмета")
    a = ap.parse_args()

    C.CAPTURES.mkdir(parents=True, exist_ok=True)
    name = f"calib_{C.stamp()}"
    full = C.CAPTURES / f"{name}.jpg"
    meta, t_cap = C.capture(full, cfg, af=a.af)

    im = Image.open(full).convert("RGB")
    W, H = im.size
    box = C.crop_box(W, H, a.size)
    size = box[2] - box[0]

    # 1) повний кадр з рамкою (половинна роздільна здатність - швидше передається)
    s = 0.5
    prev = im.resize((round(W * s), round(H * s)), Image.BILINEAR)
    d = ImageDraw.Draw(prev)
    b = [round(v * s) for v in box]
    d.rectangle(b, outline=(255, 40, 40), width=6)
    cx, cy = prev.width // 2, prev.height // 2
    d.line([cx - 40, cy, cx + 40, cy], fill=(255, 40, 40), width=3)
    d.line([cx, cy - 40, cx, cy + 40], fill=(255, 40, 40), width=3)
    ref_cm = 100.0 / cfg["capture"]["lens_position"]          # відстань, під яку задано px_per_cm (10 см)
    dist = C.distance_cm(meta) if a.af else None
    ppc = cfg["px_per_cm"] * (ref_cm / dist) if dist else cfg["px_per_cm"]
    cm = size / ppc
    where = f"~{dist:.1f} cm (autofocus)" if dist else f"{ref_cm:.0f} cm"
    label = f"crop {size}x{size} px  (~{cm:.1f} x {cm:.1f} cm at {where})"
    try:
        font = ImageFont.load_default(size=36)
    except TypeError:
        font = ImageFont.load_default()
    d.rectangle([b[0], b[1] - 48, b[0] + 18 * len(label) + 20, b[1] - 4], fill=(0, 0, 0))
    d.text((b[0] + 8, b[1] - 46), label, fill=(255, 255, 255), font=font)
    frame = C.CAPTURES / f"{name}_frame.jpg"
    prev.save(frame, quality=90)

    # 2) сама ділянка в повній роздільній здатності
    crop_im = im.crop(box)
    crop = C.CAPTURES / f"{name}_crop.jpg"
    crop_im.save(crop, quality=95)

    # 3) вхід моделі: 256×256 (ділянка квадратна, тому доповнення не потрібне)
    s256 = cfg["img_size"]
    model_in = C.CAPTURES / f"{name}_model{s256}.png"
    crop_im.resize((s256, s256), Image.LANCZOS).save(model_in)

    info = {"frame": [W, H], "crop_px": size, "crop_cm": round(cm, 2),
            "capture_s": round(t_cap, 2), "camera": meta, "system": C.sysinfo()}
    if a.af:
        info["autofocus_distance_cm"] = round(dist, 1) if dist else None
    print(json.dumps(info, ensure_ascii=False))
    if a.af:
        if dist:
            same_field = round(cfg["crop_px"] * ref_cm / dist)
            print(f"Автофокус: до предмета ≈ {dist:.1f} см (LensPosition {meta['LensPosition']:.2f} дптр).")
            print(f"Розрахунок у роботі - {ref_cm:.0f} см і ділянка {cfg['crop_px']} пікселів. "
                  f"Щоб так і було, змінюй висоту штатива, доки відстань не стане ≈ {ref_cm:.0f} см.")
            print(f"Якщо лишити ≈ {dist:.0f} см: у config.json lens_position = {meta['LensPosition']:.2f}, "
                  f"crop_px ≈ {same_field} (та сама ділянка ≈ {cfg['crop_px'] / cfg['px_per_cm']:.1f} см).")
        else:
            print("Автофокус: камера не повернула LensPosition, відстань оцінити не вдалося.")
    print("FILES: " + " ".join(C.rel(p) for p in (frame, crop, model_in)))


if __name__ == "__main__":
    main()
