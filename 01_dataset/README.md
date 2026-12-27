# Датасет і поділ на вибірки

Датасет опубліковано окремо: V. Oleshko, O. Barkovska, "Images of Electronic Solder Joints with Binary Visual Quality Labels", Harvard Dataverse, V1, 2026, doi: [10.7910/DVN/M1R8WI](https://doi.org/10.7910/DVN/M1R8WI), ліцензія CC BY-NC 4.0. Зображень у цьому репозиторії немає.

2632 смартфонні знімки паяних з'єднань FPV-дронів зі спільноти Social Drone UA, вручну кадровані й розподілені за шістьма класами: `controller_good` (254), `controller_bad` (97), `motors_good` (804), `motors_bad` (368), `power_good` (741), `power_bad` (368). Процедуру формування описано в розділі 1 роботи.

## Файли

| Файл | Зміст |
|---|---|
| `split.csv` | поділ: `file`, `class`, `group_id`, `subset` (train / val / test) |
| `split_report.txt` | кількість зображень за класами й вибірками (1575 / 523 / 534) |
| `pairs.csv` | пари схожих зображень (перцептивний хеш), перевірені вручну; `same = 1` - одне й те саме з'єднання |
| `make_split.py` | стратифікований груповий поділ 60/20/20 (StratifiedGroupKFold), схожі зображення в одній вибірці |
| `01_split_data.ipynb` | блокнот Google Colab, що запускає `make_split.py` і показує пари для ручної перевірки |
| `irfanview_crop.ahk` | скрипт AutoHotkey для прискорення кадрування в IrfanView (розділ 1) |

Шляхи в `split.csv` мають вигляд `dataset/<клас>_<номер>.jpg`: архів датасету розпаковується в теку `dataset/`.
