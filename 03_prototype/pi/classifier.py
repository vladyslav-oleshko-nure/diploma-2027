"""
classifier.py - підготовка зображення і класифікація ONNX-моделлю.
Підготовка збігається з тією, на якій модель навчалася (блокнот ML_01):
довша сторона -> 256 (LANCZOS) зі збереженням пропорцій, доповнення чорним до 256x256,
нормалізація за статистиками ImageNet. Для квадратної ділянки з камери доповнення не потрібне.
"""
import time

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

import common as C


def letterbox(im, size):
    im = ImageOps.exif_transpose(im).convert("RGB")
    w, h = im.size
    k = size / max(w, h)
    im = im.resize((max(1, round(w * k)), max(1, round(h * k))), Image.LANCZOS)
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return canvas


class Classifier:
    def __init__(self, cfg, model_path=None):
        self.cfg = cfg
        self.classes = cfg["classes"]
        self.bad = np.array([c.endswith("_bad") for c in self.classes])
        self.k = float(cfg["k_bad"])
        self.size = int(cfg["img_size"])
        self.mean = np.array(cfg["imagenet_mean"], np.float32).reshape(1, 3, 1, 1)
        self.std = np.array(cfg["imagenet_std"], np.float32).reshape(1, 3, 1, 1)
        self.model_path = str(model_path or (C.QC / cfg["model"]))
        t0 = time.perf_counter()
        self.sess = ort.InferenceSession(self.model_path, providers=["CPUExecutionProvider"])
        self.load_ms = (time.perf_counter() - t0) * 1000
        self.input = self.sess.get_inputs()[0].name

    def prepare(self, im):
        """PIL-зображення -> (тензор 1x3x256x256, зображення 256x256)."""
        sq = letterbox(im, self.size)
        x = np.asarray(sq, np.float32).transpose(2, 0, 1)[None] / 255.0
        return ((x - self.mean) / self.std).astype(np.float32), sq

    def predict(self, x):
        t0 = time.perf_counter()
        logits = self.sess.run(None, {self.input: x})[0][0].astype(np.float64)
        infer_ms = (time.perf_counter() - t0) * 1000
        e = np.exp(logits - logits.max())
        p = e / e.sum()
        base = int(p.argmax())
        adj = int((p * np.where(self.bad, self.k, 1.0)).argmax())
        return {
            "probs": {c: round(float(v), 6) for c, v in zip(self.classes, p)},
            "p_defect": round(float(p[self.bad].sum()), 6),
            "class_base": self.classes[base],
            "class": self.classes[adj],
            "verdict_base": "bad" if self.bad[base] else "good",
            "verdict": "bad" if self.bad[adj] else "good",
            "component": self.classes[adj].split("_")[0],
            "infer_ms": round(infer_ms, 2),
        }
