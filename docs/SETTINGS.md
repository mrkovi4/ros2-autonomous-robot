# Run settings

Robot constants live in `config/base_diff.yaml`. Settings for a particular field or run go to
`~/mission.yaml` on the robot; launch files load it last, so it overrides the defaults.
`config/mission.yaml` is an example. Use floats with a decimal point (`1.0`, not `1`).

## Which launch file

| Task | Node | Launch |
|---|---|---|
| Cover the whole field and return to the start | `cover_all` | `competition.launch.py` |
| Find colored objects on the floor and bring them to the start | `explore` (`task:=search`) | `explore.launch.py` |
| Find ArUco markers on the walls and visit them in order | `explore` (`task:=markers`) | `explore.launch.py` |
| Record a route with pedestal marks (test run) | `teach` | `teach.launch.py` |
| Replay the route and carry the wanted objects | `mission` | `mission.launch.py` |
| Replay the route and visit the marked points in order | `mission` (`points_only`) | `mission.launch.py` |

## cover_all

| Parameter | Example | Meaning |
|---|---|---|
| `field` | `[1.40, 0.51, 3.55, 0.54]` | m from the robot center at start to the outer walls: forward, back, left, right |
| `time_limit` | `600.0` | s, then go home |
| `speed` | `0.18` | m/s |
| `cover_cell`, `visit_tol` | `0.30`, `0.15` | smaller values cover more densely |
| `hard_margin` | `0.04` | wall clearance; increase if the robot touches walls |

## explore

Coverage parameters as above, plus task parameters prefixed with `task.`:

| Parameter | Example | Meaning |
|---|---|---|
| `task` | `search` | `search` or `markers` |
| `task.targets` | `['red', 'blue']` | search: colors or classes to collect, empty = anything |
| `task.drop_xy` | `[0.6, 0.0]` | search: preferred drop spot in the start frame (forward, left), m |
| `task.max_objects` | `3` | search: stop after this many, 0 = no limit |
| `task.order` | `[2, 1, 3]` | markers: visiting order (bound marker numbers) |
| `task.standoff` | `0.45` | markers: distance from the marker to the robot center, m |
| `task.time_limit` | `840.0` | s for the whole run |
| `task.cam_height`, `task.cam_pitch_deg`, `task.cam_hfov_deg`, `task.cam_vfov_deg`, `task.cam_x` | | camera model, calibrate on the robot |

## mission

| Parameter | Example | Meaning |
|---|---|---|
| `targets` | `['cube', 'x']` | camera classes to take, `x` = unknown object, `['']` = everything |
| `order` | `[3, 1, 2]` | pedestal order (mark numbers), default = as recorded |
| `points_only` | `true` | just visit the recorded points in `order` and return, no camera or gripper |
| `point_wait` | `1.0` | s at each point |
| `marker_start` | `true` | look at a marker at the start |
| `marker_targets` | `['1:cube', '2:cylinder,pepper']` | marker number -> classes to take |
| `marker_means_x` | `true` | a marker seen at a marker point marks the nearest pedestal as X |
| `grab_height_m`, `look_height_m`, `drop_height_m` | `0.024`, `0.10`, `0.024` | lift heights above the bottom switch, m |
| `grab_offset_m` | `0.03` | stand further forward (+) or back (-) than the pedestal mark, m |
| `align` | `true` | camera alignment before grasping (calibrated on the camera page) |
| `reapproach` | `1` | back off and approach again if alignment fails, 0 = off |
| `return_time`, `time_limit` | `780.0`, `870.0` | s: no new pedestals after / hard stop |
| `home_at_end` | `true` | return to the start at the end |

## gripper

| Parameter | Example | Meaning |
|---|---|---|
| `close_angle` | `-90.0` | larger = tighter grip |
| `open_angle` | `-200.0` | smaller = wider open |
| `tilt_down_angle`, `tilt_forward_angle` | `0.0`, `80.0` | camera tilt servo angles |
