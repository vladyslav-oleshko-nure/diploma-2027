# Навчання моделей

Навчання виконано в Google Colab (Tesla T4, Python 3.13, PyTorch 2.14.1, torchvision 0.29.1, ONNX 1.23.2, ONNX Runtime 1.32.0). Протокол і результати описано в розділі «Навчання моделей» роботи.

## Блокноти (`notebooks/`)

Запускаються по черзі; на Google Drive очікується тека `MyDrive/University/Colab` з підтеками `data` (архів датасету і `split.csv`), `code`, `prep`, `results`.

| Блокнот | Призначення |
|---|---|
| `ML_01_Zero_DCE.ipynb` | одноразова попередня обробка: довша сторона -> 256 px, Zero-DCE++ (для конфігурацій з обробкою), доповнення до 256×256 |
| `ML_02_Main.ipynb` | навчання 30 запусків, оцінювання, експорт у ONNX і перевірка збігу з PyTorch; записує модулі з `src/` |
| `ML_02_Main_pilot.ipynb` | пілотний запуск: три альтернативні варіанти етапу FT (лише валідаційна вибірка) |
| `ML_03_Summary.ipynb` | зведення всіх запусків у таблиці й рисунки |
| `ML_04_Enhancers.ipynb` | додаткова частина перевірки 4: SCI, RUAS, MSLT+, CLAHE, Zero-DCE++ лише для темних знімків |

Ваги Zero-DCE++, SCI, RUAS і MSLT+ не включено: їх завантажують із репозиторіїв авторів (посилання - у блокнотах).

## Код (`src/`)

`sq_common.py` (дані, моделі, метрики), `sq_train.py` (протокол LP-FT, експорт ONNX), `sq_summary.py` (зведення), `sq_enh.py` (методи попередньої обробки для `ML_04`).

## Результати (`results/`)

| Тека | Зміст |
|---|---|
| `runs/<конфігурація>_s<seed>/` | 30 запусків: 10 конфігурацій × seed 42, 43, 44. У кожному: `config.json`, `history.csv` (усі епохи), `metrics.json`, `predictions_val.csv`, `predictions_test.csv`, криві й матриці помилок |
| `enhancers/` | запуски `ML_04`: `e5_sci`, `e5_ruas`, `e5_mslt`, `e5_clahe`, `e5_dce_dark` × 3 seed; `_repro` - повторний запуск `e4_raw_s42` для перевірки відтворюваності середовища; `_summary` - зведена таблиця |
| `pilot/` | пілотний запуск і `pilot_val_summary.json` |
| `prep/` | параметри попередньої обробки, статистика яскравості, приклади Zero-DCE++ |
| `summary/` | `runs_all.csv`, `summary_tables.md`, рисунки |
| `colab_env/` | повний перелік пакетів і `nvidia-smi` кожної сесії Colab |

Конфігурації: `main` (MobileNetV3-Small, LP-FT, зважена CE, Zero-DCE++), `e1_lp`, `e1_scratch` (перевірка 1), `e2_mnv2`, `e2_shufflenet`, `e2_effb0`, `e2_resnet18` (перевірка 2), `e3_none`, `e3_oversample` (перевірка 3), `e4_raw` (перевірка 4, без обробки).

Модель для розгортання - **`e4_raw_s44`** (найвищий val macro-F1 серед `e4_raw`): `03_prototype/models/mnv3s.onnx`. Ваги `.pt` і ONNX-файли решти запусків не зберігаються в репозиторії: їх можна відтворити блокнотами, а моделі, використані на прототипі, є в Releases.
