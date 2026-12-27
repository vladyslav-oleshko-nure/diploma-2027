"""
sq_train.py - навчання, оцінювання та експорт моделей класифікації паяних з'єднань.
Реалізує протокол таблиці 7: LP-FT, AdamW, рання зупинка за macro-F1 на валідації,
зважена функція втрат, аугментація лише навчальної вибірки, 3 seed.
"""
import copy
import gc
import math
import csv
import json
import os
import platform
import random
import shutil
import subprocess
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

import sq_common as C

P = C.PROTOCOL
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ================================================================== дані
def load_data(prep_zip_dir, split_csv, work_dir="/content/prep"):
    """Розпаковує prep_raw.zip / prep_dce.zip і завантажує всі зображення в пам'ять GPU.
    Повертає словник data[prep][subset] = (X uint8 [N,3,256,256] на GPU, y LongTensor, імена файлів)."""
    rows = list(csv.DictReader(open(split_csv, encoding="utf-8")))
    data = {}
    for prep in ("dce", "raw"):
        d = Path(work_dir) / prep
        if not d.exists():
            shutil.rmtree(d, ignore_errors=True)
            d.mkdir(parents=True)
            with zipfile.ZipFile(Path(prep_zip_dir) / f"prep_{prep}.zip") as z:
                z.extractall(d)
        from PIL import Image
        data[prep] = {}
        for subset in ("train", "val", "test"):
            sel = [r for r in rows if r["subset"] == subset]
            names = [r["file"].replace("\\", "/").split("/")[-1] for r in sel]
            y = torch.tensor([C.CLASSES.index(r["class"]) for r in sel], dtype=torch.long)
            X = torch.empty((len(sel), 3, P["img_size"], P["img_size"]), dtype=torch.uint8)
            for i, n in enumerate(names):
                im = Image.open(d / (Path(n).stem + ".png")).convert("RGB")
                X[i] = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)
            data[prep][subset] = (X.to(DEV), y.to(DEV), names)
    return data


_MEAN = None
_STD = None


def normalize(x):
    """x: float [B,3,H,W] у діапазоні 0..1 -> нормалізація за статистиками ImageNet."""
    global _MEAN, _STD
    if _MEAN is None or _MEAN.device != x.device:
        _MEAN = torch.tensor(P["imagenet_mean"], device=x.device).view(1, 3, 1, 1)
        _STD = torch.tensor(P["imagenet_std"], device=x.device).view(1, 3, 1, 1)
    return (x - _MEAN) / _STD


# ================================================================== аугментація на GPU
def _gray(x):
    return (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])


def _rgb2hsv(x):
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    maxc, _ = x.max(1)
    minc, _ = x.min(1)
    delta = maxc - minc
    s = torch.where(maxc > 0, delta / maxc.clamp_min(1e-8), torch.zeros_like(maxc))
    dc = torch.where(delta > 0, delta, torch.ones_like(delta))
    rc, gc, bc = (maxc - r) / dc, (maxc - g) / dc, (maxc - b) / dc
    h = torch.where(maxc == r, bc - gc, torch.where(maxc == g, 2.0 + rc - bc, 4.0 + gc - rc))
    h = torch.where(delta > 0, (h / 6.0) % 1.0, torch.zeros_like(h))
    return h, s, maxc


def _hsv2rgb(h, s, v):
    i = torch.floor(h * 6.0)
    f = h * 6.0 - i
    i = i.long() % 6
    p = v * (1 - s)
    q = v * (1 - s * f)
    t = v * (1 - s * (1 - f))
    idx = i.unsqueeze(0)
    r = torch.stack([v, q, p, p, t, v]).gather(0, idx).squeeze(0)
    g = torch.stack([t, v, v, q, p, p]).gather(0, idx).squeeze(0)
    b = torch.stack([p, p, t, v, v, q]).gather(0, idx).squeeze(0)
    return torch.stack([r, g, b], 1)


def augment(x, gen):
    """Аугментація з таблиці 7 для батча x (float [B,3,H,W], 0..1) з окремими
    випадковими параметрами для кожного зображення. gen - генератор на тому самому пристрої."""
    a = P["aug"]
    B, dev = x.shape[0], x.device

    def U(lo, hi):
        return torch.rand(B, generator=gen, device=dev) * (hi - lo) + lo

    # відображення
    m = (torch.rand(B, generator=gen, device=dev) < a["hflip_p"]).view(B, 1, 1, 1)
    x = torch.where(m, x.flip(3), x)
    m = (torch.rand(B, generator=gen, device=dev) < a["vflip_p"]).view(B, 1, 1, 1)
    x = torch.where(m, x.flip(2), x)
    # поворот, масштаб, зсув (одна афінна операція, білінійна інтерполяція, поза кадром - чорне)
    ang = U(-a["rotate_deg"], a["rotate_deg"]) * math.pi / 180
    sc = U(a["scale"][0], a["scale"][1])
    tx, ty = U(-a["translate"], a["translate"]), U(-a["translate"], a["translate"])
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 0, 1] = cos, sin
    theta[:, 1, 0], theta[:, 1, 1] = -sin, cos
    theta[:, 0, 2] = -(cos * 2 * tx + sin * 2 * ty)
    theta[:, 1, 2] = -(-sin * 2 * tx + cos * 2 * ty)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    # яскравість, контраст, насиченість, відтінок
    x = (x * U(1 - a["brightness"], 1 + a["brightness"]).view(B, 1, 1, 1)).clamp(0, 1)
    c = U(1 - a["contrast"], 1 + a["contrast"]).view(B, 1, 1, 1)
    mean = _gray(x).mean((1, 2, 3), keepdim=True)
    x = (c * x + (1 - c) * mean).clamp(0, 1)
    s = U(1 - a["saturation"], 1 + a["saturation"]).view(B, 1, 1, 1)
    x = (s * x + (1 - s) * _gray(x)).clamp(0, 1)
    h, sat, v = _rgb2hsv(x)
    h = (h + U(-a["hue"], a["hue"]).view(B, 1, 1)) % 1.0
    return _hsv2rgb(h, sat, v).clamp(0, 1)


# ================================================================== моделі
def build_model(arch, pretrained):
    """Повертає (модель, голова). Голова - частина, яку навчають на етапі LP."""
    W = models
    if arch == "mnv3s":
        m = W.mobilenet_v3_small(weights=W.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, C.K)
        head = m.classifier            # 576->1024 + h-swish + dropout + 1024->6
    elif arch == "mnv2":
        m = W.mobilenet_v2(weights=W.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, C.K)
        head = m.classifier
    elif arch == "shufflenet":
        m = W.shufflenet_v2_x1_0(weights=W.ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, C.K)
        head = m.fc
    elif arch == "effb0":
        m = W.efficientnet_b0(weights=W.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, C.K)
        head = m.classifier
    elif arch == "resnet18":
        m = W.resnet18(weights=W.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, C.K)
        head = m.fc
    else:
        raise ValueError(arch)
    return m, head


def count_params(m, trainable_only=False):
    return int(sum(p.numel() for p in m.parameters() if p.requires_grad or not trainable_only))


def count_macs(m):
    """MACs для входу 1x3x256x256 (FlopCounterMode рахує FLOPs = 2*MACs)."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
        mm = copy.deepcopy(m).cpu().eval()
        with FlopCounterMode(display=False) as fc, torch.no_grad():
            mm(torch.zeros(1, 3, P["img_size"], P["img_size"]))
        return int(fc.get_total_flops() // 2)
    except Exception as e:
        print("  MACs не пораховано:", repr(e)[:120])
        return None


# ================================================================== навчання
def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_loss(imbalance, y_train):
    """Повертає функцію втрат, що дає середнє за батчем (як reduction='mean'),
    але працює і при поділі батча на частини (мікробатчі)."""
    if imbalance == "weighted":
        w = torch.tensor(C.class_weights(y_train.cpu().numpy()), dtype=torch.float32, device=DEV)
    else:
        w = torch.ones(C.K, device=DEV)

    def loss_sum(logits, y):
        return F.cross_entropy(logits, y, weight=w, reduction="sum")

    def denom(y):
        return w[y].sum()
    return loss_sum, denom, w


@torch.no_grad()
def predict(model, X, bs=256):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        out.append(model(normalize(X[i:i + bs].float() / 255)).float())
    return torch.cat(out)


@torch.no_grad()
def evaluate(model, X, y):
    logits = predict(model, X)
    loss = F.cross_entropy(logits, y).item()          # без ваг: порівнянна між запусками
    p = logits.argmax(1)
    yn, pn = y.cpu().numpy(), p.cpu().numpy()
    m = C.compute_metrics(yn, pn)
    return {"loss": loss, "acc": m["accuracy"], "macro_f1": m["macro_f1"], "logits": logits}


def train_one_epoch(model, X, y, loss_fn, opt, gen, imbalance, lp_head, micro_bs, bn_eval=False):
    if lp_head is not None:      # LP: екстрактор у режимі eval (BN заморожено), голова - train
        model.eval()
        lp_head.train()
    else:
        model.train()
        if bn_eval:              # FT із замороженими статистиками BatchNorm (варіант пілоту)
            for m_ in model.modules():
                if isinstance(m_, nn.modules.batchnorm._BatchNorm):
                    m_.eval()
    loss_sum, denom, _ = loss_fn
    n = len(y)
    if imbalance == "oversample":
        wc = torch.tensor(1.0 / np.bincount(y.cpu().numpy(), minlength=C.K), dtype=torch.float32, device=DEV)
        order = torch.multinomial(wc[y], n, replacement=True, generator=gen)
    else:
        order = torch.randperm(n, generator=gen, device=DEV)
    tot_loss, tot_w, correct = 0.0, 0.0, 0
    bs = P["batch_size"]
    for i in range(0, n, bs):
        idx = order[i:i + bs]
        yb = y[idx]
        with torch.no_grad():
            xb = normalize(augment(X[idx].float() / 255, gen))
        d = denom(yb)
        opt.zero_grad(set_to_none=True)
        for j in range(0, len(idx), micro_bs):
            out = model(xb[j:j + micro_bs])
            l = loss_sum(out, yb[j:j + micro_bs])
            (l / d).backward()
            tot_loss += l.item()
            correct += (out.argmax(1) == yb[j:j + micro_bs]).sum().item()
        tot_w += d.item()
        opt.step()
    return tot_loss / tot_w, correct / n


def train_stage(stage, model, params, lr, max_epochs, patience, cosine, min_lr, data, loss_fn,
                gen, imbalance, lp_head, micro_bs, history, ge0, bn_eval=False):
    Xtr, ytr, _ = data["train"]
    Xva, yva, _ = data["val"]
    opt = torch.optim.AdamW(params, lr=lr, betas=tuple(P["betas"]), weight_decay=P["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=min_lr) if cosine else None
    best_key, best_state, best_ep, bad = None, None, 0, 0
    t_stage = time.time()
    stop = "max_epochs"
    for ep in range(1, max_epochs + 1):
        t0 = time.time()
        lr_now = opt.param_groups[0]["lr"]
        tr_loss, tr_acc = train_one_epoch(model, Xtr, ytr, loss_fn, opt, gen, imbalance, lp_head, micro_bs, bn_eval)
        ev = evaluate(model, Xva, yva)
        if sched is not None:
            sched.step()
        key = (round(ev["macro_f1"], 10), -ev["loss"])
        improved = best_key is None or key > best_key
        if improved:
            best_key, best_ep, bad = key, ep, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        rec = {"stage": stage, "epoch": ep, "global_epoch": ge0 + ep, "lr": lr_now,
               "train_loss": tr_loss, "train_acc": tr_acc, "val_loss": ev["loss"],
               "val_acc": ev["acc"], "val_macro_f1": ev["macro_f1"],
               "epoch_time_s": round(time.time() - t0, 2), "improved": int(improved), "is_best_final": 0}
        history.append(rec)
        print(f"  {stage} {ep:3d}/{max_epochs}  lr {lr_now:.2e}  train {tr_loss:.4f}/{tr_acc:.3f}  "
              f"val {ev['loss']:.4f}/{ev['acc']:.3f}  macro-F1 {ev['macro_f1']:.4f}{'  *' if improved else ''}"
              f"  ({rec['epoch_time_s']:.1f} c)")
        if bad >= patience:
            stop = f"early_stop(patience={patience})"
            break
    model.load_state_dict(best_state)
    for h in history:
        if h["stage"] == stage and h["epoch"] == best_ep:
            h["is_best_stage"] = 1
    return {"stage": stage, "epochs_run": ep, "best_epoch": best_ep, "best_val_macro_f1": best_key[0],
            "best_val_loss": -best_key[1], "stop_reason": stop, "time_s": round(time.time() - t_stage, 1),
            "lr": lr, "max_epochs": max_epochs, "patience": patience}


def _env_info():
    info = {"python": platform.python_version(), "torch": torch.__version__,
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    try:
        import torchvision
        info["torchvision"] = torchvision.__version__
    except Exception:
        pass
    return info


def train_run(run, data_all, out_root, micro_bs=None, max_epochs_override=None, print_test=True):
    """Один повний запуск: навчання, оцінка на val і test, графіки, ONNX. Результат - тека out_root/run."""
    cfg_name, seed = C.parse_run(run)
    cfg = C.CONFIGS[cfg_name]
    data = data_all[cfg["prep"]]
    out = Path(out_root) / run
    tmp = Path("/content/run_tmp") / run
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    micro_bs = micro_bs or P["batch_size"]
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    t_run = time.time()

    set_seed(seed)
    gen = torch.Generator(device=DEV)
    gen.manual_seed(seed)
    model, head = build_model(cfg["arch"], pretrained=cfg["mode"] != "scratch")
    model = model.to(DEV)
    ytr = data["train"][1]
    loss_fn = make_loss("weighted" if cfg["imbalance"] == "weighted" else "none", ytr)
    history, stages = [], []

    def cap(e):
        return min(e, max_epochs_override) if max_epochs_override else e

    print(f"=== {run}: {C.ARCH_NAMES[cfg['arch']]}, {C.MODE_NAMES[cfg['mode']]}, "
          f"{C.IMB_NAMES[cfg['imbalance']]}, prep={cfg['prep']}, seed={seed}, GPU={_env_info()['gpu']}")
    if cfg["mode"] in ("lpft", "lp"):
        for p_ in model.parameters():
            p_.requires_grad = False
        for p_ in head.parameters():
            p_.requires_grad = True
        n_lp = count_params(model, trainable_only=True)
        stages.append(train_stage("LP", model, [p_ for p_ in model.parameters() if p_.requires_grad],
                                  P["lp_lr"], cap(P["lp_max_epochs"]), P["lp_patience"], False, None,
                                  data, loss_fn, gen, cfg["imbalance"], head, micro_bs, history, 0))
        for p_ in model.parameters():
            p_.requires_grad = True
    else:
        n_lp = None
    if cfg["mode"] == "lpft":
        stages.append(train_stage("FT", model, model.parameters(), P["ft_lr"], cap(P["ft_epochs"]),
                                  P["ft_patience"], True, P["ft_min_lr"], data, loss_fn, gen,
                                  cfg["imbalance"], None, micro_bs, history, len(history),
                                  bn_eval=P.get("ft_bn_frozen", False)))
    if cfg["mode"] == "scratch":
        stages.append(train_stage("SCRATCH", model, model.parameters(), P["scratch_lr"], cap(P["scratch_epochs"]),
                                  P["scratch_patience"], True, P["scratch_min_lr"], data, loss_fn, gen,
                                  cfg["imbalance"], None, micro_bs, history, 0))
    # позначити обрану (фінальну) епоху
    last = stages[-1]
    for h in history:
        if h["stage"] == last["stage"] and h["epoch"] == last["best_epoch"]:
            h["is_best_final"] = 1
    train_time = round(time.time() - t_run, 1)

    # ---------------- оцінювання найкращої контрольної точки
    metrics = {"run": run, "config": cfg_name, "seed": seed}
    for subset in ("val", "test"):
        X, y, names = data[subset]
        logits = predict(model, X)
        prob = torch.softmax(logits, 1).cpu().numpy()
        pred = prob.argmax(1)
        yn = y.cpu().numpy()
        metrics[subset] = C.compute_metrics(yn, pred)
        metrics[subset]["loss"] = float(F.cross_entropy(logits, y).item())
        metrics[subset]["bootstrap_95ci"] = C.bootstrap_ci(yn, pred, P["bootstrap_n"], seed=0)
        with open(tmp / f"predictions_{subset}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["file", "true", "pred", "correct"] + [f"p_{c}" for c in C.CLASSES])
            for n_, t_, p_, pr in zip(names, yn, pred, prob):
                w.writerow([n_, C.CLASSES[t_], C.CLASSES[p_], int(t_ == p_)] + [f"{v:.6f}" for v in pr])

    # ---------------- збереження моделі, складність, ONNX
    torch.save(model.state_dict(), tmp / "best_model.pt")
    metrics["model"] = {
        "arch": cfg["arch"], "params_total": count_params(model), "params_trainable_lp": n_lp,
        "macs_256": count_macs(model), "checkpoint_mb": round((tmp / "best_model.pt").stat().st_size / 2**20, 3),
    }
    metrics["onnx"] = export_onnx(model, tmp / "model.onnx", data["val"][0])
    metrics["stages"] = stages
    metrics["train_time_s"] = train_time
    metrics["total_time_s"] = round(time.time() - t_run, 1)

    with open(tmp / "history.csv", "w", newline="", encoding="utf-8") as f:
        keys = ["stage", "epoch", "global_epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc",
                "val_macro_f1", "epoch_time_s", "improved", "is_best_stage", "is_best_final"]
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for h in history:
            w.writerow({k: h.get(k, 0) for k in keys})
    C.plot_curves(history, tmp / "curves.png", f"{run}: криві навчання")
    C.plot_confusion(metrics["test"]["confusion"], tmp / "confusion_test.png", f"{run}: матриця помилок (test)")
    C.plot_confusion(metrics["val"]["confusion"], tmp / "confusion_val.png", f"{run}: матриця помилок (val)")
    config = {"run": run, "config_name": cfg_name, "seed": seed, **cfg, "protocol": copy.deepcopy(P),
              "micro_batch": micro_bs, "max_epochs_override": max_epochs_override,
              "train_class_counts": np.bincount(ytr.cpu().numpy(), minlength=C.K).tolist(),
              "class_weights": [round(float(v), 4) for v in loss_fn[2].cpu()],
              "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "env": _env_info()}
    C.save_json(config, tmp / "config.json")
    C.save_json(metrics, tmp / "metrics.json")       # metrics.json = ознака завершеного запуску

    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(tmp, out)
    t = metrics["test"]
    msg = f"--- {run} готово за {metrics['total_time_s'] / 60:.1f} хв. val macro-F1 {metrics['val']['macro_f1']:.4f}"
    if print_test:
        msg += (f" | test macro-F1 {t['macro_f1']:.4f}, accuracy {t['accuracy']:.4f}, "
                f"escape {t['quality_2class']['escape_rate']:.4f}")
    print(msg)
    del model
    torch.cuda.empty_cache()
    return metrics


def export_onnx(model, path, Xval):
    """Експорт у ONNX (вхід 1x3x256x256) і перевірка збігу з PyTorch на валідаційній вибірці."""
    res = {"ok": False}
    m = copy.deepcopy(model).cpu().eval()
    x = torch.zeros(1, 3, P["img_size"], P["img_size"])
    attempts = [dict(dynamo=True, opset_version=18, external_data=False),
                dict(dynamo=True, opset_version=18),
                dict(dynamo=False, opset_version=17)]
    errors = []
    for kw in attempts:
        try:
            for f_ in path.parent.glob(path.name + "*"):
                f_.unlink()
            torch.onnx.export(m, (x,), str(path), input_names=["input"], output_names=["logits"], **kw)
            res["export_args"] = {k: v for k, v in kw.items()}
            break
        except Exception as e:
            errors.append(f"{kw}: {repr(e)[:200]}")
    else:
        res["errors"] = errors
        print("  ONNX: експорт не вдався:", *errors, sep="\n   ")
        return res
    try:
        import onnx
        import onnxruntime as ort
        mo = onnx.load(str(path))                 # підтягує зовнішні дані, якщо вони є
        onnx.save_model(mo, str(path), save_as_external_data=False)
        for f_ in path.parent.glob(path.name + ".data"):
            f_.unlink()
        onnx.checker.check_model(str(path))
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        iname = sess.get_inputs()[0].name
        max_diff, agree = 0.0, 0
        with torch.no_grad():
            for i in range(len(Xval)):
                xi = normalize(Xval[i:i + 1].float().cpu() / 255)
                pt = m(xi).numpy()
                on = sess.run(None, {iname: xi.numpy().astype(np.float32)})[0]
                max_diff = max(max_diff, float(np.abs(pt - on).max()))
                agree += int(pt.argmax() == on.argmax())
        res.update({"ok": True, "opset": mo.opset_import[0].version,
                    "size_mb": round(path.stat().st_size / 2**20, 3),
                    "parity_max_abs_diff": max_diff, "parity_argmax_agreement": agree / len(Xval),
                    "parity_n": len(Xval), "onnxruntime": ort.__version__, "onnx": onnx.__version__})
        print(f"  ONNX: {res['size_mb']} МБ, opset {res['opset']}, max|Δ| {max_diff:.2e}, "
              f"збіг класів {agree}/{len(Xval)}")
    except Exception as e:
        res["parity_error"] = repr(e)[:300]
        print("  ONNX: перевірка не вдалася:", repr(e)[:300])
    return res


def run_queue(runs, data_all, out_root):
    """Запускає всі незавершені запуски по черзі. Завершені (є metrics.json) пропускає."""
    done = [r for r in runs if (Path(out_root) / r / "metrics.json").exists()]
    todo = [r for r in runs if r not in done]
    print(f"Завершено: {len(done)}, у черзі: {len(todo)}")
    for r in todo:
        oom = False
        try:
            train_run(r, data_all, out_root)
        except torch.cuda.OutOfMemoryError:
            oom = True
        if oom:
            print(f"!!! {r}: не вистачило пам'яті GPU, повторюю з мікробатчами по 64 (ефективний батч 128)")
            gc.collect()
            torch.cuda.empty_cache()
            train_run(r, data_all, out_root, micro_bs=64)
    print("Черга завершена.")


# ================================================================== пілот: швидкість навчання етапу FT
PILOT_CANDIDATES = {
    "ft_lr_2e-4": {"ft_lr": 2e-4},
    "ft_lr_1e-4": {"ft_lr": 1e-4},
    "ft_lr_1e-4_bnfrozen": {"ft_lr": 1e-4, "ft_bn_frozen": True},
}


def run_pilot(data_all, pilot_root, candidates=None):
    """Навчає main (3 seed) для кожного варіанта параметрів FT. Тест у виводі не показується:
    рішення приймається лише за валідаційною вибіркою. Завершені запуски пропускаються."""
    candidates = candidates or PILOT_CANDIDATES
    base = copy.deepcopy(P)
    try:
        for name, ov in candidates.items():
            for s in C.SEEDS:
                out = Path(pilot_root) / name
                run = f"main_s{s}"
                if (out / run / "metrics.json").exists():
                    print(f"{name}/{run}: вже є, пропускаю")
                    continue
                P.clear(); P.update(copy.deepcopy(base)); P.update(ov)
                print(f"##### пілот {name}: {ov}")
                train_run(run, data_all, out, print_test=False)
    finally:
        P.clear(); P.update(base)
    print("Пілот завершено. Протокол повернуто до вихідного.")


def pilot_table(results_root, pilot_root, candidates=None):
    """Порівняння варіантів ЛИШЕ за валідаційною вибіркою."""
    candidates = candidates or PILOT_CANDIDATES
    rows = [("ft_lr_5e-4 (протокол)", Path(results_root))] + [(n, Path(pilot_root) / n) for n in candidates]
    print(f"{'варіант':<24}{'val macro-F1 (3 seed)':>24}{'LP best':>9}{'провал FT':>11}{'епоха FT':>10}{'n':>3}")
    out = {}
    for name, root in rows:
        vf, lpb, dips, eps = [], [], [], []
        for s in C.SEEDS:
            d = root / f"main_s{s}"
            if not (d / "metrics.json").exists():
                continue
            m = C.load_json(d / "metrics.json")
            vf.append(m["val"]["macro_f1"])
            st = {x["stage"]: x for x in m["stages"]}
            lpb.append(st["LP"]["best_val_macro_f1"])
            eps.append(st["FT"]["best_epoch"])
            h = list(csv.DictReader(open(d / "history.csv", encoding="utf-8")))
            ft = [float(x["val_macro_f1"]) for x in h if x["stage"] == "FT"][:5]
            dips.append(st["LP"]["best_val_macro_f1"] - min(ft))
        if not vf:
            print(f"{name:<24}{'-':>24}")
            continue
        sd = np.std(vf, ddof=1) if len(vf) > 1 else 0.0
        print(f"{name:<24}{np.mean(vf):>16.4f} ± {sd:.4f}{np.mean(lpb):>9.4f}{np.mean(dips):>11.4f}"
              f"{np.mean(eps):>10.1f}{len(vf):>3}")
        out[name] = {"val_macro_f1": vf, "lp_best": lpb, "ft_dip": dips, "ft_best_epoch": eps}
    C.save_json(out, Path(pilot_root) / "pilot_val_summary.json")
    print("\nпровал FT = наскільки val macro-F1 падає в перші 5 епох FT нижче найкращого LP (менше - краще)")
    return out
