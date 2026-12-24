# sim

Simulators for the planning and control code, run on a laptop without the robot or ROS.

```bash
python3 sim_cover.py all        # field coverage (cover_core) on all mazes, images in out/
python3 sim_cover.py island -v  # one maze with the core log
python3 matrix.py --quick       # coverage regression
python3 sim_teach.py            # teach and repeat (route, replay, ICP start)
python3 sim_mission.py          # full pick-and-place mission
python3 sim_explore.py search   # autonomous search and collect
python3 sim_explore.py markers  # autonomous marker tour
```

Requires numpy (matplotlib for images). Robot dimensions are the DIFF_* constants in sim_cover.py.
