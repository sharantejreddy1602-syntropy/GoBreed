"""Cooperative checks for the single shared Blackwell GPU. No global settings."""
import os
import subprocess
import threading
import time


def smi(field):
    s = subprocess.run(["nvidia-smi", "-i", "0", "--query-" + field,
                        "--format=csv,noheader,nounits"], capture_output=True, text=True,
                       check=True, timeout=5)
    return s.stdout.strip()


def gpu_pids():
    return {int(line.strip()) for line in smi("compute-apps=pid").splitlines() if line.strip()}


def snapshot():
    values = smi("gpu=name,memory.total,memory.free,utilization.gpu,temperature.gpu").split(",")
    name, total, free, util, temp = [x.strip() for x in values]
    return dict(name=name, total_MiB=int(total), free_MiB=int(free),
                utilization_percent=float(util), temperature_C=float(temp))


def check_idle():
    snap = snapshot()
    if "Blackwell" not in snap["name"] or snap["total_MiB"] < 90000:
        raise RuntimeError("Unexpected GPU")
    if gpu_pids() or snap["utilization_percent"] > 5 or snap["free_MiB"] < 0.9 * snap["total_MiB"]:
        raise RuntimeError("GPU is occupied. Defer the benchmark.")
    return snap


class Watch:
    def __init__(self):
        self.done = threading.Event()
        self.reason = None
        self.samples = 0
        self.thread = threading.Thread(target=self._monitor, daemon=True)

    def __enter__(self):
        for i in range(3):
            if i:
                time.sleep(0.8)
            self.start = check_idle()
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.done.set()
        self.thread.join(timeout=6)

    def _monitor(self):
        while not self.done.wait(0.4):
            try:
                self.samples += 1
                if gpu_pids() - {os.getpid()}:
                    self.reason = "Another GPU job appeared. Stopping this benchmark."
                    return
            except Exception:
                self.reason = "GPU monitoring unavailable. Stopping this benchmark."
                return

    def check(self, *, poll=False):
        if self.reason:
            raise RuntimeError(self.reason)
        if poll and gpu_pids() - {os.getpid()}:
            raise RuntimeError("GPU acquired by another job. Stopping this benchmark.")
