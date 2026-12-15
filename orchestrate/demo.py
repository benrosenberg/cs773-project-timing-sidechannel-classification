#!/usr/bin/env python3
"""
Live-demo driver (experimenter side). Runs a sequence of workloads on the
victim tenant, prints what is running ("ground truth") and records the schedule
to demo_schedule.csv so the observer's live predictions can be scored later.

Run observer1's live classifier first (in an SSH session on observer1):
    cd ~/sc && python3 live_infer.py --dst 10.2.3.2 --train-from features.npz --every 2

Then, from the JupyterHub:
    python3 orchestrate/demo.py                      # default order
    python3 orchestrate/demo.py --shuffle            # random order (shows it is not scripted)
    python3 orchestrate/demo.py --defense pad        # same, with victim-side padding on
"""
import argparse
import csv
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import config as C  # noqa: E402
from common import HERE, get_slice, run_parallel  # noqa: E402
from orchestrate import victim_defense  # noqa: E402
from orchestrate.collect import KILL, start_reflector, workload_jobs  # noqa: E402

DEFAULT = ["idle", "bulk_transfer", "ml_allreduce", "web_serving",
           "periodic_checkpoint", "video_streaming", "parameter_server", "voip"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workloads", default=",".join(DEFAULT))
    ap.add_argument("--seconds", type=int, default=40, help="per workload")
    ap.add_argument("--shuffle", action="store_true")
    ap.add_argument("--defense", default="none", choices=list(victim_defense.MODES))
    ap.add_argument("--out", default=os.path.join(HERE, "demo_schedule.csv"))
    a = ap.parse_args()

    names = a.workloads.split(",")
    if a.shuffle:
        random.shuffle(names)
    s = get_slice()
    nodes = {n: s.get_node(n) for n in C.NODES}
    start_reflector(nodes)                      # observer2 must be echoing probes
    victim_defense.apply(nodes, a.defense)

    rows = []
    try:
        for name in names:
            t0 = time.time()
            print(f"{time.strftime('%H:%M:%S')}  NOW RUNNING: {name:20s} (defense: {a.defense})",
                  flush=True)
            jobs = workload_jobs(nodes, name, a.seconds, random.randrange(1 << 30), "med", "demo")
            if jobs:
                run_parallel(jobs)
            else:
                time.sleep(a.seconds)
            run_parallel([(nodes[n], KILL) for n in C.VICTIM_TENANT])
            rows.append(dict(workload=name, start=f"{t0:.1f}", end=f"{time.time():.1f}"))
    finally:
        if a.defense != "none":
            victim_defense.apply(nodes, "none")
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["workload", "start", "end"])
            w.writeheader()
            w.writerows(rows)
        print(f"schedule written to {a.out}")


if __name__ == "__main__":
    main()
