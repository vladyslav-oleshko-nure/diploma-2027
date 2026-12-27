#!/bin/bash
# Власна Wi-Fi-мережа прототипу.
# Якщо протягом 60 с після запуску Pi не підключився до жодної відомої Wi-Fi-мережі,
# вмикається точка доступу qc-hotspot (адреса Pi в ній - 10.42.0.1).
AP=qc-hotspot
for i in $(seq 1 30); do
    state=$(nmcli -t -g GENERAL.STATE device show wlan0 2>/dev/null | cut -d' ' -f1)
    con=$(nmcli -t -g GENERAL.CONNECTION device show wlan0 2>/dev/null)
    if [ "$state" = "100" ] && [ -n "$con" ] && [ "$con" != "$AP" ]; then
        echo "Wi-Fi: підключено до \"$con\", точка доступу не потрібна"
        exit 0
    fi
    sleep 2
done
echo "Wi-Fi: відомих мереж немає, вмикаю точку доступу $AP"
nmcli connection up "$AP"
