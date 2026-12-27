"""
common.py - спільні функції прототипу: конфігурація, зйомка, обрізання, стан системи.
Розташування на Pi: ~/qc/scripts/common.py
"""
import json
import os
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

QC = Path.home() / "qc"
CAPTURES = QC / "captures"
LOGS = QC / "logs"
CONFIG = QC / "config.json"


def load_config():
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    return cfg


def stamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def rel(path):
    """Шлях відносно домашньої теки - так його зручно забирати з ПК через scp."""
    return str(Path(path).relative_to(Path.home())).replace(os.sep, "/")


def capture(out_jpg, cfg, af=False):
    """Знімок повного кадру через rpicam-still.
    af=False - ручний фокус (lens_position з конфігурації); af=True - один цикл автофокусу перед знімком.
    Повертає (метадані камери або {}, тривалість у секундах)."""
    c = cfg["capture"]
    out_jpg = Path(out_jpg)
    meta_path = out_jpg.with_suffix(".meta.json")
    fake = os.environ.get("QC_FAKE_CAPTURE")          # лише для перевірки без камери
    t0 = time.perf_counter()
    if fake:
        shutil.copy(fake, out_jpg)
        lens = os.environ.get("QC_FAKE_LENS")
        return ({"LensPosition": float(lens)} if lens else {}), time.perf_counter() - t0
    base = ["rpicam-still", "-n", "-t", str(c["timeout_ms"]),
            "--width", str(c["width"]), "--height", str(c["height"]),
            "-q", str(c["quality"])]
    if af:
        base += ["--autofocus-mode", "auto", "--autofocus-on-capture"]
    else:
        base += ["--autofocus-mode", "manual", "--lens-position", str(c["lens_position"])]
    base += ["-o", str(out_jpg)]
    r = subprocess.run(base + ["--metadata", str(meta_path), "--metadata-format", "json"],
                       capture_output=True, text=True)
    if r.returncode != 0:                               # стара версія rpicam-apps без --metadata
        r = subprocess.run(base, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if r.returncode != 0 or not out_jpg.exists():
        raise RuntimeError("rpicam-still не зміг зробити знімок:\n" + r.stderr[-1500:])
    meta = {}
    if meta_path.exists():
        try:
            m = json.loads(meta_path.read_text())
            keys = ["ExposureTime", "AnalogueGain", "DigitalGain", "Lux", "LensPosition",
                    "ColourTemperature", "FocusFoM"]
            meta = {k: m[k] for k in keys if k in m}
        except Exception:
            pass
    return meta, dt


def distance_cm(meta):
    """Відстань фокусування за метаданими камери: LensPosition у діоптріях, 1 / дптр = метри."""
    lp = meta.get("LensPosition")
    if not lp or lp <= 0:
        return None
    return 100.0 / lp


def crop_box(width, height, size):
    """Квадратна ділянка size×size по центру кадру (не більша за менший бік кадру)."""
    size = int(min(size, width, height))
    left = (width - size) // 2
    top = (height - size) // 2
    return left, top, left + size, top + size


def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return ""


def sysinfo():
    """Температура, частота процесора і стан тротлінгу (vcgencmd)."""
    t = _run(["vcgencmd", "measure_temp"])             # temp=45.2'C
    f = _run(["vcgencmd", "measure_clock", "arm"])     # frequency(48)=1800404352
    th = _run(["vcgencmd", "get_throttled"])           # throttled=0x0
    out = {}
    try:
        out["temp_c"] = float(t.split("=")[1].split("'")[0])
    except Exception:
        out["temp_c"] = None
    try:
        out["arm_mhz"] = round(int(f.split("=")[1]) / 1e6)
    except Exception:
        out["arm_mhz"] = None
    out["throttled"] = th.split("=")[1] if "=" in th else None
    return out
