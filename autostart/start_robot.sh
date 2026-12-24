#!/bin/bash
# Start the whole robot on boot: the Studica driver, then competition.launch.py
# (lidar, motors, cover_all waiting for START; SLAM starts on START).
# Installed on the robot as ~/robot_autostart/start_robot.sh (copy it there after changes).
#
#   bash ~/robot_autostart/start_robot.sh   # run by hand
#   journalctl -u robot -f                  # log when started by systemd

# ~/.bashrc is not sourced by systemd, so take its source/export lines to get the same
# ROS environment as in a terminal (CycloneDDS, workspace paths).
eval "$(grep -E '^[[:space:]]*(source|export|\.)[[:space:]]' "$HOME/.bashrc")"

# stop everything started here on exit
trap 'kill 0' EXIT

echo "[start_robot] RMW=$RMW_IMPLEMENTATION"
sleep 5                                   # let the VMX and Wi-Fi come up

echo "[start_robot] драйвер Studica"
ros2 launch studica_control studica_launch.py &
sleep 10                                  # the driver brings up CAN, Titan and the IMU

echo "[start_robot] лидар + моторы + cover_all"
ros2 launch my_robot competition.launch.py &

wait
