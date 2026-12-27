#!/bin/bash
# qc - керування прототипом безпосередньо на Raspberry Pi (через SSH з будь-якого комп'ютера).
# Ті самі команди, що й qc.ps1 на ПК, але результати лишаються на Pi.
# Встановлення: sudo install -m 755 ~/qc/scripts/qc.sh /usr/local/bin/qc
PY="$HOME/qc/venv/bin/python"
S="$HOME/qc/scripts"
TMP=$(mktemp)
trap 'rm -f "$TMP"' EXIT
export PYTHONIOENCODING=utf-8
IP=$(hostname -I | awk '{print $1}')

# виконати скрипт, показати вивід без службового рядка FILES і підказати, як забрати файли
run() {
    "$PY" "$@" > "$TMP" || { cat "$TMP"; echo "Помилка під час виконання."; exit 1; }
    grep -v '^FILES:' "$TMP"
}
files_hint() {
    local f
    f=$(grep '^FILES:' "$TMP" | tail -1 | cut -c7-)
    [ -z "$f" ] && return
    echo "Файли на Pi (забрати на свій комп'ютер - виконати там, не на Pi):"
    for p in $f; do echo "  scp ${USER:-$(whoami)}@$IP:$p ."; done
}

cmd="$1"; shift
case "$cmd" in
    calibrate)
        opts=""
        for a in "$@"; do
            if [[ "$a" =~ ^[0-9]+$ ]]; then opts="$opts --size $a"
            elif [ "$a" = "af" ]; then opts="$opts --af"
            else echo "Невідомий параметр: $a. Приклади: qc calibrate | qc calibrate 900 | qc calibrate af"; exit 1; fi
        done
        run "$S/calibrate.py" $opts
        files_hint
        ;;
    inspect)
        node=other; state=unknown; n=1; size=""; note=""
        for a in "$@"; do
            case "$a" in
                power|motors|controller|other) node="$a" ;;
                bad|good|unknown) state="$a" ;;
                *px) size="--size ${a%px}" ;;
                *) if [[ "$a" =~ ^[0-9]+$ ]]; then n="$a"; else note="${note:+$note }$a"; fi ;;
            esac
        done
        noteopt=""
        [ -n "$note" ] && noteopt="--note-b64 $(printf '%s' "$note" | base64 -w0)"
        for ((k = 1; k <= n; k++)); do
            if ((k > 1)); then
                read -r -p "Трохи зсунь плату й натисни Enter (q - зупинити серію): " ans
                [ "$ans" = "q" ] && break
            fi
            echo "--- Знімок $k з $n ---"
            run "$S/qc_inspect.py" --node "$node" --state "$state" $size $noteopt
        done
        files_hint
        echo "Журнал усіх оцінок: ~/qc/logs/inspect_log.csv"
        ;;
    check)
        [ -f "$HOME/qc/data/dataset.zip" ] || { echo "Немає ~/qc/data/dataset.zip (його копіює qc check з ПК)."; exit 1; }
        run "$S/check.py" "$HOME/qc/data/dataset.zip"
        ;;
    benchmark)
        echo "Бенчмарк: 5 моделей x 2 режими (усі ядра, 1 потік), ~5 хв."
        for t in 0 1; do
            for m in mnv3s.onnx shufflenet.onnx mnv2.onnx effb0.onnx resnet18.onnx; do
                run "$S/benchmark.py" --model "$m" --threads "$t"
            done
        done
        echo "Результати: ~/qc/logs/benchmark.csv"
        ;;
    *)
        echo "Команди прототипу:"
        echo "  qc calibrate [розмір] [af]   - тестовий знімок з рамкою ділянки; af - оцінка відстані автофокусом"
        echo "  qc inspect [вузол] [стан] [N] [розмірpx] [\"примітка\"]"
        echo "                               - оцінка з'єднання; без параметрів - один знімок"
        echo "                                 вузол: power | motors | controller; стан: bad | good; N - серія знімків"
        echo "  qc check                     - тестова вибірка датасету і порівняння з результатами навчання (~2 хв)"
        echo "  qc benchmark                 - затримка і пам'ять 5 архітектур (~5 хв)"
        ;;
esac
