# Прототип системи оцінювання якості пайки: встановлення і використання

Інструкція до програмного забезпечення прототипу з дипломної роботи. Прототип фотографує паяне з'єднання камерою Raspberry Pi, класифікує знімок моделлю MobileNetV3-Small у форматі ONNX і веде журнал усіх оцінок. Керування виконується з ПК під Windows однією командою `qc` через SSH.

Файли цієї теки:

| Файл | Призначення |
|---|---|
| `qc.ps1` | керування прототипом з ПК (PowerShell) |
| `pi/common.py` | спільні функції: конфігурація, знімок камерою, параметри системи |
| `pi/classifier.py` | підготовка зображення (як під час навчання) і класифікація в ONNX Runtime |
| `pi/calibrate.py` | тестовий знімок з рамкою ділянки обрізання |
| `pi/qc_inspect.py` | оцінка з'єднання і запис у журнал |
| `pi/check.py`, `pi/check_expected.csv` | перевірка відповідності результатам навчання на тестовій вибірці |
| `pi/benchmark.py` | вимірювання затримки і пам'яті |
| `pi/config.default.json` | конфігурація за замовчуванням |
| `threshold_k.py` | відтворення вибору коефіцієнта зсуву порогу k |
| `pi/qc.sh` | команда `qc` безпосередньо на Pi (для входу через SSH з будь-якого комп'ютера) |
| `pi/qc-wifi-fallback.sh`, `pi/qc-wifi-fallback.service` | резервна власна Wi-Fi-мережа прототипу |

## 1. Обладнання і програмне забезпечення

- Raspberry Pi 4 Model B (8 ГБ), активне охолодження, блок живлення 5,1 В / 3 А.
- Raspberry Pi Camera Module 3 (стандартна лінза) на штативі, на відстані ≈ 10 см від з'єднання.
- LED-лампа розсіяного світла для роботи за недостатнього освітлення.
- Raspberry Pi OS Lite (64-bit). Перевірено з Python 3.13.5, ONNX Runtime 1.32.0, NumPy 2.2.4, Pillow 11.1.0.
- ПК з Windows 10/11, Windows PowerShell 5.1 і вбудованим клієнтом OpenSSH.

## 2. Підготовка Raspberry Pi

1. Запиши Raspberry Pi OS Lite (64-bit) програмою Raspberry Pi Imager. У налаштуваннях Imager задай ім'я пристрою, користувача, Wi-Fi і ввімкни SSH.
2. Після першого запуску дізнайся IPv4-адресу Pi командою `hostname -I`. Бажано закріпити її за Pi в роутері (резервування DHCP за MAC-адресою): ім'я пристрою з Windows визначається ненадійно, тому далі використовується IP-адреса.

## 3. ПК: вхід на Pi без пароля

У PowerShell на ПК (замість `<user>` і `<ip>` підстав свої значення):

```powershell
ssh-keygen -t ed25519 -f $env:USERPROFILE\.ssh\diploma
scp $env:USERPROFILE\.ssh\diploma.pub <user>@<ip>:diploma.pub
ssh <user>@<ip>
```

На Pi:

```bash
mkdir -p ~/.ssh && chmod 700 ~/.ssh
cat ~/diploma.pub >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys
rm ~/diploma.pub
exit
```

Знову на ПК створи псевдонім `qc` (саме так, а не в Блокноті: Блокнот може зберегти файл як `config.txt`):

```powershell
Set-Content -Path $env:USERPROFILE\.ssh\config -Encoding ascii -Value @"
Host qc
    HostName <ip>
    User <user>
    IdentityFile ~/.ssh/diploma
    ConnectTimeout 10
    ServerAliveInterval 15
    ServerAliveCountMax 4
"@
ssh qc "hostname; uptime"
```

Остання команда має виконатися без пароля. Приватний ключ `diploma` нікому не передається і в репозиторій не додається.

## 4. Pi: середовище Python

Після `ssh qc`:

```bash
sudo apt update && sudo apt full-upgrade -y && sudo reboot
```

Після перезавантаження знову `ssh qc`:

```bash
sudo apt install -y python3-venv python3-numpy python3-pil
mkdir -p ~/qc/models ~/qc/scripts ~/qc/captures ~/qc/logs ~/qc/data
python3 -m venv --system-site-packages ~/qc/venv
~/qc/venv/bin/pip install --upgrade pip onnxruntime
~/qc/venv/bin/python -c "import onnxruntime, numpy, PIL; print(onnxruntime.__version__, numpy.__version__, PIL.__version__)"
```

PyTorch на Pi не потрібен: модель запускається через ONNX Runtime.

## 5. ПК: встановлення команди `qc`

1. Поклади цю теку на ПК як `Documents\qc` (має вийти `Documents\qc\qc.ps1` і `Documents\qc\pi\...`).
2. Поклади моделі ONNX у `Documents\qc\models` під такими назвами:

| Файл | Модель | Запуск у результатах навчання |
|---|---|---|
| `mnv3s.onnx` | MobileNetV3-Small (робоча модель) | `e4_raw_s44` |
| `shufflenet.onnx` | ShuffleNetV2 ×1.0 | `e2_shufflenet_s42` |
| `mnv2.onnx` | MobileNetV2 | `e2_mnv2_s42` |
| `effb0.onnx` | EfficientNet-B0 | `e2_effb0_s42` |
| `resnet18.onnx` | ResNet18 | `e2_resnet18_s42` |

   Для роботи прототипу потрібна лише `mnv3s.onnx`; решта використовуються тільки в бенчмарку.

3. Дозволь запуск локальних скриптів, додай команду `qc` у профіль PowerShell і скопіюй моделі та скрипти на Pi:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
Get-ChildItem -Recurse $env:USERPROFILE\Documents\qc | Unblock-File
if (!(Test-Path $PROFILE)) { New-Item -ItemType File -Force -Path $PROFILE | Out-Null }
Add-Content $PROFILE 'function qc { & "$env:USERPROFILE\Documents\qc\qc.ps1" @args }'
. $PROFILE
scp (Get-ChildItem $env:USERPROFILE\Documents\qc\models\*.onnx).FullName qc:qc/models/
qc deploy
```

`qc deploy` повторюється після кожної зміни скриптів. Наявний `~/qc/config.json` на Pi при цьому не перезаписується; якщо його немає, він створюється з `config.default.json`.

## 6. Команди

| Команда | Що робить |
|---|---|
| `qc deploy` | копіює скрипти на Pi і показує поточну конфігурацію |
| `qc calibrate [розмір] [af]` | тестовий знімок: кадр з рамкою ділянки, сама ділянка і вхід моделі 256×256; файли відкриваються на ПК. `af` - один цикл автофокусу і оцінка відстані до предмета |
| `qc inspect [вузол] [стан] [N] ["примітка"]` | оцінка з'єднання; без параметрів - один знімок і результат; N - серія з паузою між знімками для зсуву плати (`q` - зупинити) |
| `qc check` | прогін тестової вибірки датасету на Pi і порівняння з прогнозами, збереженими під час навчання |
| `qc benchmark` | затримка і пам'ять п'яти архітектур (усі ядра і 1 потік), ≈ 5 хв |
| `qc pull` | завантаження всіх знімків і журналів з Pi в `Documents\qc\pi_data` |

Параметри `inspect` необов'язкові й можуть ідти в будь-якому порядку:

- вузол: `power`, `motors` або `controller`. Якщо вказано, а модель вважає, що на знімку інший вузол, виводиться попередження;
- стан: `bad` або `good` - відомий оператору стан з'єднання. Записується в журнал (для оцінювання тестів) і на роботу моделі не впливає;
- N: кількість знімків у серії;
- розмір ділянки, напр. `900px`: сторона квадрата обрізання замість `crop_px` з конфігурації (для вузлів, менших за ряд майданчиків моторів; підбирається за `qc calibrate <розмір>` так, щоб група з'єднань займала ≈ 3/4 ширини ділянки);
- примітка в лапках: тип дефекту, чи ввімкнено лампу тощо.

Приклади: `qc inspect` - один знімок без позначок; `qc inspect power bad 5 "недостатньо припою; лампа увімк."` - серія для тесту.

## 7. Типовий сеанс роботи

1. Встанови камеру на штатив над з'єднанням і, якщо освітлення недостатнє, увімкни LED-лампу.
2. `qc calibrate` - з'єднання має бути всередині червоної рамки, бажано по центру. Якщо прототип переносили, перевір відстань: `qc calibrate af` має показати ≈ 10 см; інакше зміни висоту штатива.
3. `qc inspect` для кожного з'єднання; під час тестів - з вузлом, станом і приміткою, щоб журнал можна було оцінити.
4. `qc pull` наприкінці сеансу.

Безпека: на плату з дефектною пайкою живлення не подається. Після виправлення плату вперше вмикають через smoke stopper.

## 8. Конфігурація `~/qc/config.json`

| Параметр | Значення за замовчуванням | Зміст |
|---|---|---|
| `crop_px` | 1450 | сторона квадратної ділянки в центрі кадру, пікселів (≈ 4,1 см на відстані 10 см) |
| `px_per_cm` | 358 | масштаб кадру на відстані 10 см |
| `img_size` | 256 | розмір входу моделі |
| `capture.width`, `capture.height` | 4608, 2592 | роздільна здатність знімка |
| `capture.timeout_ms` | 1500 | час на автоекспозицію і баланс білого перед знімком |
| `capture.quality` | 95 | якість JPEG |
| `capture.lens_position` | 10.0 | ручний фокус у діоптріях (1 / відстань у метрах; 10 = 10 см) |
| `model` | `models/mnv3s.onnx` | модель для `inspect` |
| `k_bad` | 1.75 | коефіцієнт зсуву порогу для класів `*_bad` |
| `classes`, `imagenet_mean`, `imagenet_std` | - | порядок класів і нормалізація, як під час навчання |

## 9. Журнали і результати

На Pi (і після `qc pull` - у `pi_data` на ПК):

- `captures/insp_<час>_<вузол>_<стан>.jpg`, `..._crop.jpg`, `..._model256.png` - повний кадр, ділянка і вхід моделі для кожної оцінки;
- `logs/<id оцінки>.json` - повний запис однієї оцінки;
- `logs/inspect_log.csv` - один рядок на оцінку: вердикт і клас з порогом k та без нього, ймовірність дефекту і всіх шести класів, збіг компонента з указаним вузлом, час знімка, підготовки й класифікації, температура і частота процесора, стан тротлінгу, витримка, аналогове підсилення, освітленість за оцінкою камери, позиція лінзи;
- `logs/check_<час>.json` - результат `qc check`;
- `logs/benchmark.csv` - результати `qc benchmark`.

## 10. Відтворення результатів з роботи

- Відповідність моделі на Pi результатам навчання: покласти архів датасету в `Documents\qc\data\dataset.zip` і виконати `qc check`. Очікувано: збіг класу 100 %, macro-F1 80,1 %.
- Затримка інференсу: `qc benchmark` (результат - `logs\benchmark.csv`).
- Вибір k:

```bash
python threshold_k.py results/e4_raw_s44/predictions_val.csv results/e4_raw_s44/predictions_test.csv
```

## 11. Відомі обмеження і проблеми

- Модель розрізняє лише шість класів і завжди обирає один з них. Стороння річ у кадрі теж отримає один із класів, іноді з високою впевненістю. За те, щоб під камерою було саме паяне з'єднання зазначеного вузла, відповідає оператор; якщо модель вважає, що це інший вузол, `inspect` виводить попередження.
- Якщо команда `qc` довго нічого не виводить, найімовірніше, не встановлюється SSH-з'єднання: перевір `ssh qc "hostname"` і IP-адресу в `~/.ssh/config`.
- Автофокус дає лише приблизну оцінку відстані (похибка до кількох сантиметрів), тому робочі знімки виконуються з ручним фокусом.

## 12. Резервна власна Wi-Fi-мережа

Якщо після запуску Pi протягом 60 с не підключився до жодної відомої мережі, він вмикає власну точку доступу `soldering-qc` (WPA2); Pi в ній має адресу 10.42.0.1, комп'ютер отримує адресу автоматично. Інтернету в цій мережі немає.

Налаштування (один раз, на Pi, поки він у звичайній мережі; пароль - не коротший за 8 символів):

```bash
sudo nmcli connection add type wifi ifname wlan0 con-name qc-hotspot autoconnect no ssid soldering-qc mode ap wifi.band bg wifi.channel 6 ipv4.method shared ipv4.addresses 10.42.0.1/24 ipv6.method disabled wifi-sec.key-mgmt wpa-psk wifi-sec.proto rsn wifi-sec.pairwise ccmp wifi-sec.group ccmp wifi-sec.psk 'ПАРОЛЬ'
sudo install -m 755 ~/qc/scripts/qc-wifi-fallback.sh /usr/local/bin/
sudo install -m 644 ~/qc/scripts/qc-wifi-fallback.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable qc-wifi-fallback.service
```

Потрібні NetworkManager (є в Raspberry Pi OS), встановлений код країни Wi-Fi і пакет `dnsmasq-base`. На ПК в `~/.ssh/config` додається псевдонім `qc-ap` (HostName 10.42.0.1); `qc.ps1` сам використовує його, якщо ПК має адресу 10.42.0.x (або задати `$env:QC_HOST = "qc-ap"`). Вимкнути точку доступу вручну: `sudo nmcli connection down qc-hotspot`.

## 13. Робота безпосередньо на Pi

Для входу з будь-якого комп'ютера (Windows, macOS, Linux) без `qc.ps1` на Pi встановлюється команда `qc` з тими самими параметрами:

```bash
sudo install -m 755 ~/qc/scripts/qc.sh /usr/local/bin/qc
```

Далі після `ssh <user>@<адреса Pi>` доступні `qc calibrate [розмір] [af]`, `qc inspect [вузол] [стан] [N] [розмірpx] ["примітка"]`, `qc check`, `qc benchmark`. Результати лишаються на Pi; після команди виводяться готові рядки `scp` для завантаження зображень на свій комп'ютер. Для входу за паролем на Pi має бути дозволено `PasswordAuthentication yes`.

