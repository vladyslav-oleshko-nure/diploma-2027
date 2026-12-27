# Візуальний контроль якості пайки FPV-дронів на Raspberry Pi

Матеріали магістерської роботи (Vladyslav Oleshko, науковий керівник - O. Barkovska, 2026).

Легка згорткова мережа MobileNetV3-Small, донавчена за схемою LP-FT на власному датасеті з 2632 смартфонних знімків паяних з'єднань (6 класів: controller / motors / power × good / bad), експортована в ONNX і розгорнута на прототипі з Raspberry Pi 4 та Camera Module 3. Прототип перевірено на реальному FPV-дроні.

## Датасет

V. Oleshko, O. Barkovska, "Images of Electronic Solder Joints with Binary Visual Quality Labels", Harvard Dataverse, V1, 2026, doi: [10.7910/DVN/M1R8WI](https://doi.org/10.7910/DVN/M1R8WI). Ліцензія CC BY-NC 4.0. Зображень у цьому репозиторії немає, лише поділ на вибірки.

## Структура

| Тека | Зміст |
|---|---|
| `01_dataset/` | поділ на вибірки (`split.csv`), звіт поділу, пари схожих зображень, скрипти |
| `02_training/` | блокноти Google Colab, вихідний код, результати 30 запусків (без ваг), пілотний запуск, порівняння методів попередньої обробки, зведені таблиці, середовище |
| `03_prototype/` | програмне забезпечення прототипу (ПК і Raspberry Pi), робоча модель `models/mnv3s.onnx`, інструкція `INSTRUCTIONS.md` |
| `04_experiments/` | результати розгортання: перевірка відповідності, бенчмарк, перевірка на реальному дроні |
| `docs/` | рисунки роботи (`figures/`), публікації (`publications/`), текст роботи (`thesis/`) |

Кожна тека має власний `README.md`. Великі файли - у [Releases](../../releases): моделі ONNX п'яти архітектур, повнорозмірні кадри камери з перевірки на дроні.

## Як відтворити

1. Завантажити датасет за DOI.
2. Навчання: блокноти `02_training/notebooks/ML_01…ML_04` у Google Colab (див. `02_training/README.md`).
3. Прототип: `03_prototype/INSTRUCTIONS.md`.
4. Поріг рішення k = 1,75: `python 03_prototype/threshold_k.py 02_training/results/runs/e4_raw_s44/predictions_val.csv 02_training/results/runs/e4_raw_s44/predictions_test.csv`.

## Публікації

- Олешко В. М., Барковська О. Ю. Тези доповіді // Проблеми інформатизації : 14-та міжнар. наук.-техн. конф., 19–20 листопада 2026 р. - Т. 3. - `docs/publications/`.
- Датасет на Harvard Dataverse (див. вище).

## Ліцензія

Код - MIT (`LICENSE`). Датасет - CC BY-NC 4.0. Ваги Zero-DCE++ та інших сторонніх моделей не включено, їх слід завантажувати з джерел авторів.
