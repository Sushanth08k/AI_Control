"""Run a module while sampling its memory.

    python -m bench.memwatch bench.cross_section_eval --assemble -q
    python -m bench.memwatch --child pytest -q      # run in a child process (for pytest,
                                                     # which captures this process's output)

Prints peak resident memory and the lowest free system memory seen, every few
seconds to stderr and as a summary at the end. Stops the run if free system
memory drops below CONTROL_MIN_FREE_MB (default 150 MB).
"""
from __future__ import annotations

import importlib
import os
import sys
import threading
import time

import psutil


def run_child(module, args) -> int:
    import subprocess
    floor = int(os.getenv("CONTROL_MIN_FREE_MB", "150"))
    child = subprocess.Popen([sys.executable, "-W", "ignore", "-m", module, *args])
    ps = psutil.Process(child.pid)
    peak, low, last, start = 0, 10 ** 9, 0.0, time.time()
    while child.poll() is None:
        try:
            rss = sum(p.memory_info().rss for p in [ps] + ps.children(recursive=True)) // 2 ** 20
        except psutil.Error:
            rss = 0
        avail = psutil.virtual_memory().available // 2 ** 20
        peak, low = max(peak, rss), min(low, avail)
        if time.time() - last > 60:
            print(f"[mem] rss={rss} MB free={avail} MB", file=sys.stderr, flush=True)
            last = time.time()
        if avail < floor:
            print(f"[mem] free memory {avail} MB below {floor} MB, stopping", file=sys.stderr, flush=True)
            child.kill()
            break
        time.sleep(0.5)
    print(f"[mem] peak rss={peak} MB, lowest free={low} MB, time={time.time() - start:.0f}s", file=sys.stderr, flush=True)
    return child.wait()


def main() -> int:
    if sys.argv[1] == "--child":
        return run_child(sys.argv[2], sys.argv[3:])
    module, args = sys.argv[1], sys.argv[2:]
    proc = psutil.Process()
    stats = {"peak_rss": 0, "min_avail": 10 ** 9, "stop": False}
    floor = int(os.getenv("CONTROL_MIN_FREE_MB", "150"))

    def sample():
        last = 0.0
        while not stats["stop"]:
            rss = proc.memory_info().rss // 2 ** 20
            avail = psutil.virtual_memory().available // 2 ** 20
            stats["peak_rss"] = max(stats["peak_rss"], rss)
            stats["min_avail"] = min(stats["min_avail"], avail)
            if time.time() - last > 15:
                print(f"[mem] rss={rss} MB free={avail} MB", file=sys.stderr, flush=True)
                last = time.time()
            if avail < floor:
                print(f"[mem] free memory {avail} MB below {floor} MB, stopping", file=sys.stderr, flush=True)
                os._exit(3)
            time.sleep(0.5)

    t = threading.Thread(target=sample, daemon=True)
    t.start()
    start = time.time()
    try:
        rc = importlib.import_module(module).main(args) or 0
    finally:
        stats["stop"] = True
        print(f"[mem] peak rss={stats['peak_rss']} MB, lowest free={stats['min_avail']} MB, "
              f"time={time.time() - start:.0f}s", file=sys.stderr, flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
