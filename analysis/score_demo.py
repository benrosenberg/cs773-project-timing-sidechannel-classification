#!/usr/bin/env python3
"""
Score the observer's live predictions against the experimenter's schedule.

    python3 analysis/score_demo.py demo_schedule.csv live_predictions.csv [--skip 12]

A prediction at time t counts for the workload running at t, ignoring the first
--skip seconds after each switch: the classifier looks at the last 10 s, so it
needs about one window to "see" the new workload.
"""
import argparse
import csv
from collections import Counter, defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("schedule")
    ap.add_argument("predictions")
    ap.add_argument("--skip", type=float, default=12.0)
    ap.add_argument("--column", default="smoothed_pred", choices=["smoothed_pred", "raw_pred"])
    a = ap.parse_args()

    sched = [(r["workload"], float(r["start"]), float(r["end"])) for r in csv.DictReader(open(a.schedule))]
    hits, total = Counter(), Counter()
    seen = defaultdict(Counter)
    for r in csv.DictReader(open(a.predictions)):
        t = float(r["time"])
        for name, s, e in sched:
            if s + a.skip <= t <= e:
                total[name] += 1
                hits[name] += r[a.column] == name
                seen[name][r[a.column]] += 1
                break
    print(f"{'workload':22s} {'correct':>9s}  most common predictions")
    for name, _, _ in sched:
        n = total[name]
        top = ", ".join(f"{k} {v}" for k, v in seen[name].most_common(3))
        print(f"{name:22s} {hits[name]:3d}/{n:<3d}    {top}")
    all_n = sum(total.values())
    print(f"\noverall: {sum(hits.values())}/{all_n} = {sum(hits.values()) / max(all_n, 1):.1%} "
          f"({a.column}, first {a.skip:g} s after each switch skipped)")


if __name__ == "__main__":
    main()
