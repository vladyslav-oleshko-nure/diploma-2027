"""
benchmark.py - затримка інференсу і пам'ять для однієї ONNX-моделі на Raspberry Pi
(протокол перевірки 2: вхід 1x3x256x256, батч 1, 20 прогрівальних і 100 вимірювань).
Кожна модель запускається окремим процесом, щоб пікова пам'ять стосувалася лише її.
Запуск на Pi:  ~/qc/venv/bin/python ~/qc/scripts/benchmark.py --model mnv2.onnx --threads 4
"""
import argparse
import csv
import json
import resource
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

import common as C

FREQ = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")


def rss_mb():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024
    return None


def cur_mhz():
    try:
        return int(FREQ.read_text()) // 1000
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="файл у ~/qc/models")
    ap.add_argument("--threads", type=int, default=0, help="потоки ONNX Runtime; 0 - за замовчуванням (усі ядра)")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--runs", type=int, default=100)
    a = ap.parse_args()

    path = C.QC / "models" / a.model
    base_rss = rss_mb()
    so = ort.SessionOptions()
    if a.threads:
        so.intra_op_num_threads = a.threads
    t0 = time.perf_counter()
    sess = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
    load_ms = (time.perf_counter() - t0) * 1000
    name = sess.get_inputs()[0].name
    x = np.random.default_rng(0).standard_normal((1, 3, 256, 256)).astype(np.float32)

    before = C.sysinfo()
    for _ in range(a.warmup):
        sess.run(None, {name: x})
    times, freqs = [], []
    for i in range(a.runs):
        t = time.perf_counter()
        sess.run(None, {name: x})
        times.append((time.perf_counter() - t) * 1000)
        if i % 10 == 0:
            freqs.append(cur_mhz())
    after = C.sysinfo()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024     # КБ -> МБ (Linux)
    t = np.array(times)
    freqs = [f for f in freqs if f]
    row = {
        "time": C.stamp(), "model": a.model, "size_mb": round(path.stat().st_size / 2**20, 2),
        "threads": a.threads or "default", "warmup": a.warmup, "runs": a.runs,
        "mean_ms": round(float(t.mean()), 2), "std_ms": round(float(t.std(ddof=1)), 2),
        "median_ms": round(float(np.median(t)), 2), "p95_ms": round(float(np.percentile(t, 95)), 2),
        "min_ms": round(float(t.min()), 2), "max_ms": round(float(t.max()), 2),
        "load_ms": round(load_ms, 1), "peak_rss_mb": round(peak, 1),
        "model_mem_mb": round(peak - base_rss, 1) if base_rss else None,
        "temp_before_c": before["temp_c"], "temp_after_c": after["temp_c"],
        "mhz_min": min(freqs) if freqs else None, "mhz_max": max(freqs) if freqs else None,
        "throttled_after": after["throttled"], "onnxruntime": ort.__version__,
    }
    C.LOGS.mkdir(parents=True, exist_ok=True)
    out = C.LOGS / "benchmark.csv"
    new = not out.exists()
    with open(out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    thr = "усі ядра" if not a.threads else ("1 потік" if a.threads == 1 else f"{a.threads} потоки")
    print(f"{a.model:<16} ({thr}): середнє {row['mean_ms']:.1f} мс (медіана {row['median_ms']:.1f}, "
          f"p95 {row['p95_ms']:.1f}), пам'ять {row['peak_rss_mb']:.0f} МБ, "
          f"CPU {row['temp_before_c']}->{row['temp_after_c']} °C, {row['mhz_min']}-{row['mhz_max']} МГц, "
          f"throttled={row['throttled_after']}")


if __name__ == "__main__":
    main()
