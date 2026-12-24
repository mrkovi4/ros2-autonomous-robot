#!/usr/bin/env bash
# Read-only health report for the robot: temperature, CPU, devices, ROS processes, config, logs.
# Starts, moves or deletes nothing. Best run right after a run:
#   bash ~/ros2_ws/src/my_robot/tools/robot_check.sh > ~/check.txt 2>&1
H() { echo; echo "===== $* ====="; }
WS=~/ros2_ws
PKG=$WS/src/my_robot

H "время / работает"
date; uptime
H "температура / частота / торможение (до 75 °C норма, 80+ режет частоту; throttled 0 — не тормозил)"
# no vcgencmd on the VMX image, read /sys instead
echo "температура $(( $(cat /sys/class/thermal/thermal_zone0/temp)/1000 )) °C"
echo "частота $(( $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq)/1000 )) из $(( $(cat /sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq)/1000 )) МГц"
echo "throttled $(cat /sys/devices/platform/soc/soc:firmware/get_throttled 2>/dev/null || echo '?')"
H "диск / память"
df -h / | tail -1; free -m | sed -n 1,2p
H "кто ест процессор (топ-12)"
top -b -n1 | sed -n 7,19p
H "автозапуск robot.service (на тренировках с mission — должен быть inactive)"
systemctl is-active robot 2>&1; systemctl is-enabled robot 2>&1
H "устройства: лидар, камера"
ls -l /dev/ttyUSB* /dev/video* 2>&1
H "ядро: обрывы USB, мало питания, ошибки (последние 30)"
(dmesg 2>/dev/null || journalctl -k --no-pager 2>/dev/null) | grep -iE 'under-?voltage|usb .*disconnect|error|fail|reset|throttl' | tail -30
H "процессы ROS сейчас (сироты от прошлых запусков?)"
ps -eo pid,etime,pcpu,cmd | grep -E 'ros2|_node|slam|my_robot|vision|mission|teach|gripper|diff_drive|manual_composition' | grep -v grep | cut -c1-160
H "какой код грузит ROS (должен быть ~/ros2_ws/src/my_robot — сборка --symlink-install) и узлы"
(source /opt/ros/humble/setup.bash; source $WS/install/setup.bash
 python3 -c "import my_robot.mission_core as m, os; print('mission_core:', os.path.realpath(m.__file__))" 2>&1
 echo "узлов: $(ros2 pkg executables my_robot 2>/dev/null | wc -l) (норма 15)")
for f in spot.py vision.py mission_core.py mission.py gripper.py vision_learn.py; do
  s=$PKG/my_robot/$f; printf '%-18s %s\n' "$f" "$( [ -f $s ] && date -r $s '+%d.%m %H:%M' || echo НЕТ)"
done
H "python: opencv, aruco, сеть «глаз»"
python3 -c "import cv2; print('cv2', cv2.__version__, 'aruco', hasattr(cv2, 'aruco'))" 2>&1
ls -l ~/vision_models/ 2>&1
H "камера: примеры, модель, доводка"
for d in ~/vision_data/*/; do [ -d "$d" ] && printf '%-24s %s\n' "$(basename $d)" "$(ls $d*.jpg 2>/dev/null | wc -l)"; done
python3 - <<'EOF' 2>&1
import os, numpy as np
p = os.path.expanduser('~/vision_data/model.npz')
if os.path.isfile(p):
    d = np.load(p, allow_pickle=False)
    print('модель:', [str(x) for x in d['classes']], 'отпечаток', str(d['feat']), 'примеры для unknown:', 'Xn' in d)
else:
    print('модели НЕТ (не нажимали «Обучить»)')
for f in ('align.json', 'align_ignore.png'):
    q = os.path.expanduser('~/vision_data/' + f)
    print(f, 'есть' if os.path.isfile(q) else 'НЕТ (доводка не откалибрована)')
EOF
H "~/mission.yaml"
cat ~/mission.yaml 2>&1
H "~/teach.yaml: метки"
grep -nE 'kind|id:' ~/teach.yaml 2>/dev/null | head -30 || echo 'нет ~/teach.yaml'
H "~/markers.yaml"
cat ~/markers.yaml 2>&1 | head -20
H "последний лог ROS: ошибки и предупреждения"
L=$(ls -td ~/.ros/log/*/ 2>/dev/null | head -1); echo "$L"
grep -hE 'ERROR|WARN|Traceback|застрял|не доехал|НЕ |доводка|ИТОГ|ПРОВЕРЬ|часы|буксую|не готов' "$L"*.log 2>/dev/null | tail -60 | cut -c1-220
H "лог автозапуска (последние ошибки)"
journalctl -u robot --no-pager -n 300 2>/dev/null | grep -iE 'error|warn|traceback|died|exit' | tail -20 | cut -c1-200
echo; echo "===== конец ====="
