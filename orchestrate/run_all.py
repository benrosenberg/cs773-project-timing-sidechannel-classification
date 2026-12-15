#!/usr/bin/env python3
"""
Run every data-collection phase in order, unattended and resumable.

    python3 orchestrate/run_all.py --plan plan.json

plan.json (written by the notebook):
  {"phases": [{"tag": "base", "runs": 20, "probe_seconds": 40,
               "intensity": "med", "background": false, "trunk_mode": "droptail"}, ...],
   "defense_cost": true, "renew_days": 5}

Each phase is collect.py with those options; finished runs are skipped, so
re-launching after an interruption continues where it stopped. Progress is
written to run_all_status.json for the notebook's progress cell.
"""
import argparse
import datetime
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from orchestrate import collect, defense_cost  # noqa: E402

STATUS = os.path.join(HERE, "run_all_status.json")


def status(**kw):
    kw["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(STATUS, "w") as f:
        json.dump(kw, f, indent=1)


def maybe_renew(days):
    """Keep the slice lease at least ~1 day ahead."""
    try:
        from common import get_slice
        s = get_slice()
        end = (datetime.datetime.now(datetime.timezone.utc)
               + datetime.timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S %z")
        s.renew(end)
        print(f"[run_all] slice renewed until {end}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[run_all] renew skipped: {e}", flush=True)


def phase_args(p):
    args = ["--tag", p["tag"], "--runs", str(p.get("runs", 20)),
            "--probe-seconds", str(p.get("probe_seconds", 40)),
            "--intensity", p.get("intensity", "med"),
            "--trunk-mode", p.get("trunk_mode", "droptail"),
            "--victim-defense", p.get("victim_defense", "none")]
    if p.get("workloads"):
        args += ["--workloads", p["workloads"]]
    if p.get("background"):
        args.append("--background")
    return args


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    a = ap.parse_args()
    plan = json.load(open(a.plan))
    phases = plan["phases"]
    done = []
    for i, p in enumerate(phases):
        status(state="running", phase=p["tag"], phase_index=i, n_phases=len(phases), done=done)
        maybe_renew(plan.get("renew_days", 5))
        print(f"\n===== phase {i+1}/{len(phases)}: {p['tag']} =====", flush=True)
        try:
            collect.main(phase_args(p))
            done.append(p["tag"])
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            if "MB free" in str(e):                 # disk nearly full: stop everything
                status(state="stopped: disk full", phase=p["tag"], phase_index=i,
                       n_phases=len(phases), done=done)
                print("[run_all] stopped: not enough disk space", flush=True)
                return
            print(f"[run_all] phase {p['tag']} failed; continuing with the next one", flush=True)
    if plan.get("defense_cost", True):
        status(state="running", phase="defense_cost", phase_index=len(phases),
               n_phases=len(phases), done=done)
        try:
            defense_cost.main(["--modes", plan.get("cost_modes", "none,switch-tenant,victim-shape,victim-pad")])
            done.append("defense_cost")
        except Exception:  # noqa: BLE001
            traceback.print_exc()
    status(state="finished", phase=None, phase_index=len(phases), n_phases=len(phases), done=done)
    print("[run_all] all phases finished", flush=True)


if __name__ == "__main__":
    main()
