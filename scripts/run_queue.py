"""Run training jobs one after another; survives crashes and can be paused.

    python scripts/run_queue.py configs/a.yaml:1 configs/b.yaml:1

Each job is config:seed and counts as done once its scores.json exists. A crashed job continues from
its last finished epoch, at most MAX_FAILS times. Create runs/PAUSE to stop the GPU work within
seconds (the current epoch is redone later) and delete it to continue. Only one queue can run at a time.
"""
import msvcrt
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

os.environ.setdefault("OMP_NUM_THREADS", "2")  # the GPU does the work; spare threads only starve other programs
PAUSE, MAX_FAILS = Path("runs/PAUSE"), 4


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


def run(config, seed):
    cfg = yaml.safe_load(Path(config).read_text())
    name = f"{cfg['run_name']}_s{seed}"
    done, fails = Path("runs") / name / "scores.json", 0
    while not done.exists():
        if PAUSE.exists():
            log("paused before", name)
            while PAUSE.exists():
                time.sleep(2)
            log("continuing")
        log("start", name)
        with open(f"runs/{name}.log", "a") as f:
            p = subprocess.Popen([sys.executable, "-u", "-m", "aerosurrogate.train", "--config", config,
                                  "--seed", str(seed), "--resume"], stdout=f, stderr=subprocess.STDOUT)
            try:
                while p.poll() is None and not PAUSE.exists():
                    time.sleep(2)
            finally:
                if p.poll() is None:  # paused, or the queue itself is stopping
                    subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
                    p.wait()
        if PAUSE.exists() or done.exists():
            continue
        fails += 1
        log(name, "ended without scores, exit", p.returncode)
        if fails >= MAX_FAILS:
            log("GAVE UP on", name)
            return False
    log("done", name)
    return True


if __name__ == "__main__":
    lock = open("runs/queue.lock", "a+")
    lock.seek(0)
    try:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        raise SystemExit("another queue is already running")
    for job in sys.argv[1:]:
        config, seed = job.rsplit(":", 1)
        if not run(config, int(seed)):
            raise SystemExit(1)
    log("queue finished")
