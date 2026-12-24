# my_robot

**English** | [Русский](README.ru.md)

ROS 2 package for an autonomous competition robot on the Studica VMX platform: a differential
drive base (two motors, turns in place like a tank), a 2D lidar, a gripper with a lift and a claw,
and a camera mounted on the gripper.

Tasks:

- **Field coverage**: drive through every reachable part of an unknown field and return to the
  start (`cover_all`).
- **Search and collect**: explore an unknown field on its own, find objects of the requested
  colors with the camera, pick them up and bring them to the start zone (`explore task:=search`).
- **Marker tour**: explore the field, find ArUco markers on the walls with the camera, put them
  on the map and visit them in the given order (`explore task:=markers`).
- **Teach and repeat with pick and place**: an operator drives the route once with a gamepad and
  marks the pedestals; then the robot repeats it on its own, recognizes the objects and carries
  the wanted ones to the drop zone (`teach` + `mission`).
- **Computer vision**: color blobs, ArUco markers and object recognition trained from a few
  examples on the robot, with a web UI for tuning (`vision`).

## How it works

- **Localization**: wheel odometry with IMU heading (`odom`) and `slam_toolbox` on a filtered
  scan (`scan_filter` removes the robot body).
- **Coverage** (`cover_core.py`): occupancy grid, the field split into coverage cells, Dijkstra
  paths to the nearest unvisited cell, frontier exploration, a second pass through narrow
  passages, return home. The tank driver knows where it can turn in place and reverses out of
  dead ends.
- **Autonomous tasks** (`task_base.py`, `search_core.py`, `marker_core.py`): the coverage
  planner explores the field while camera detections are projected onto the map (a camera model
  for objects on the floor, the lidar ray for markers on walls). Found objects become obstacles
  on the map since the lidar can't see them, and drop spots are chosen so that an object never
  closes a passage.
- **Teach and repeat** (`teach_core.py`, `route.py`, `replay.py`): the recorded path becomes a
  graph and routes are planned only on it. At start the current scan is matched to the recorded
  one (ICP), so an imprecise start placement doesn't matter.
- **Mission** (`mission_core.py`): visit pedestals, recognize the object, align the gripper using
  the camera, grasp and deliver, with retries and time limits.
- **Vision** (`vision.py`, `vision_learn.py`): color blobs, ArUco markers and learning from
  examples (MobileNetV2 features + a small classifier trained on the robot), with a web UI for
  tuning.

The planning and control cores are plain Python + numpy without ROS, so they can be tested in the
simulators in `sim/`.

## Hardware

Studica VMX with a navX IMU, Titan motor controller (2 drive motors and a lift motor with
encoders), YDLIDAR, USB camera, 2 servos and 2 limit switches.

## Layout

```
my_robot/     nodes and modules
launch/       launch files
config/       robot parameters (base_diff.yaml), example run settings, SLAM settings
sim/          simulators and the coverage regression check
autostart/    systemd service to start on boot
tools/        robot_check.sh, robot health report
docs/         run settings reference
```

## Build and run

Requires Ubuntu 22.04, ROS 2 Humble, `slam_toolbox`, `joy`, `ydlidar_ros2_driver`, the Studica
`studica_control` driver, plus numpy, PyYAML and OpenCV.

```bash
mkdir -p ~/ros2_ws/src && cd ~/ros2_ws/src
git clone https://github.com/mrkovi4/ros2-autonomous-robot.git my_robot
cd ~/ros2_ws && colcon build --symlink-install --packages-select my_robot
source install/setup.bash
ros2 launch studica_control studica_launch.py   # Studica driver, always first
```

| Command | What it does |
|---|---|
| `ros2 launch my_robot drive.launch.py` | manual driving with a gamepad (hold L1), gripper control |
| `ros2 launch my_robot competition.launch.py` | field coverage, started with the button on the robot |
| `ros2 launch my_robot explore.launch.py task:=search targets:=red,blue` | search and collect objects |
| `ros2 launch my_robot explore.launch.py task:=markers` | find and visit the markers |
| `ros2 launch my_robot teach.launch.py` | record the route and pedestal marks |
| `ros2 launch my_robot mission.launch.py` | replay the route and carry the objects |

Robot parameters are in `config/base_diff.yaml`; settings for a particular run (field size, time,
which objects to take) go to `~/mission.yaml`, see `config/mission.yaml` and `docs/SETTINGS.md`.

## Simulation

No robot or ROS needed:

```bash
cd sim
python3 sim_cover.py all        # coverage on test mazes (images need matplotlib)
python3 sim_teach.py            # teach and repeat with a random start offset
python3 sim_mission.py          # full pick and place mission
python3 sim_explore.py search   # search and collect on the test mazes
python3 sim_explore.py markers  # marker tour
```

The autonomous tasks are so far tested in simulation only (3 mazes x 2 runs): search and collect
succeeds in 4 of 6 runs and collects 3 of 4 objects in the others; the marker tour succeeds in
5 of 6, with markers mapped to within 1-4 cm. The camera model (`cam_*` in `task_base.py`) has to
be calibrated before running them on the robot.

## License

MIT, see [LICENSE](LICENSE).
