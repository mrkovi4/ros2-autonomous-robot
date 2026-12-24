#!/usr/bin/env python3
"""
Start and stop the navigation stack (odom + SLAM) as a child process.

Navigation is started on the start button so that odometry and the map begin exactly where the
robot stands, not where it was powered on.

  nav = NavProcess('ros2 launch my_robot nav.launch.py', log=print)
  nav.start()   # fresh odometry and empty map, log in ~/.ros/nav_run.log
  nav.stop()    # SIGINT -> SIGTERM -> SIGKILL until the whole process group is gone
"""
import os
import signal
import subprocess
import time


class NavProcess:
    def __init__(self, cmd, log=print, logfile='~/.ros/nav_run.log'):
        self.cmd = cmd
        self.log = log
        self.logfile = os.path.expanduser(logfile)
        self.proc = None
        self._out = None

    def start(self):
        self.stop()
        os.makedirs(os.path.dirname(self.logfile), exist_ok=True)
        self._out = open(self.logfile, 'w')
        self.proc = subprocess.Popen(
            self.cmd.split(), stdout=self._out, stderr=subprocess.STDOUT, start_new_session=True
        )
        self.log('запускаю навигацию: одометрия с нуля + пустая карта SLAM...')

    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def died(self):
        """Return True if it was started and exited on its own (see ~/.ros/nav_run.log)."""
        return self.proc is not None and self.proc.poll() is not None

    def stop(self):
        p = self.proc
        if p is None:
            return
        self.proc = None
        # Must finish in under 5 s: launch kills this node 5 s after Ctrl+C, and a surviving nav
        # stack
        # would end up running twice on the next start.
        for sig, wait_s in ((signal.SIGINT, 2.5), (signal.SIGTERM, 1.0), (signal.SIGKILL, 0.5)):
            try:
                os.killpg(p.pid, sig)
            except ProcessLookupError:
                break
            end = time.monotonic() + wait_s
            gone = False
            while time.monotonic() < end:
                p.poll()
                try:
                    os.killpg(p.pid, 0)
                except ProcessLookupError:
                    gone = True
                    break
                time.sleep(0.1)
            if gone:
                break
        if self._out is not None:
            self._out.close()
            self._out = None
        self.log('навигация остановлена')

    @staticmethod
    def _is_nav(argv):
        """
        Check whether argv belongs to our navigation stack.

        Matches executables and launch arguments only: a substring match (pgrep -f) would
        also hit a terminal that just has "nav.launch.py" on its command line.
        """
        if not argv:
            return False
        exe = argv[0]
        if exe.endswith(('/async_slam_toolbox_node', '/my_robot/odom', '/my_robot/scan_filter')):
            return True
        if exe.endswith('/static_transform_publisher') and any(
            a.endswith('__node:=laser_tf') for a in argv
        ):
            return True
        # python3 .../ros2 launch my_robot nav.launch.py ...
        head = [os.path.basename(a) for a in argv[:2]]
        if 'ros2' in head and 'launch' in argv[1:4]:
            k = argv.index('launch')
            return any(os.path.basename(a) == 'nav.launch.py' for a in argv[k + 1:k + 3])
        return False

    @staticmethod
    def kill_leftovers(log=print):
        """Kill navigation processes left over from previous runs. Returns how many were found."""
        me = {os.getpid(), os.getppid()}
        pids = set()
        for d in os.listdir('/proc'):
            if not d.isdigit() or int(d) in me:
                continue
            try:
                with open(f'/proc/{d}/cmdline', 'rb') as f:
                    argv = [a.decode(errors='ignore') for a in f.read().split(b'\0') if a]
            except OSError:
                continue
            if NavProcess._is_nav(argv):
                pids.add(int(d))
        if not pids:
            return 0
        n = len(pids)
        log(f'нашёл {n} процесс(ов) навигации от прошлого запуска — убираю (иначе два SLAM)')
        for sig, wait_s in ((signal.SIGINT, 2.0), (signal.SIGKILL, 0.5)):
            for pid in list(pids):
                try:
                    os.kill(pid, sig)
                except (ProcessLookupError, PermissionError):
                    pids.discard(pid)
            end = time.monotonic() + wait_s
            while pids and time.monotonic() < end:
                for pid in list(pids):
                    try:
                        os.kill(pid, 0)
                    except (ProcessLookupError, PermissionError):
                        pids.discard(pid)
                time.sleep(0.1)
        return n
