#!/usr/bin/env python3
"""
Generate a SYNTHETIC dataset in exactly the format collect.py writes, so the
analysis pipeline can be tested before (or without) FABRIC access.
Do NOT report results from this data - it is a crude toy model of queueing.

    python3 analysis/synth.py --tag synth --runs 10
"""
import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from workloads.catalog import WORKLOADS  # noqa: E402

DT = 0.001
CAP = 100e6 / 8            # bytes/s on the trunk
BUF = 250_000


def offered_load(name, T, rng, scale=1.0):
    """Offered bytes per ms in each direction (fwd = A->B, rev = B->A)."""
    n = int(T / DT)
    f, r = np.zeros(n), np.zeros(n)
    t = np.arange(n) * DT
    if name == "bulk_transfer":
        f[:] = CAP * DT * 1.3 * scale; r[:] = 0.03 * CAP * DT
    elif name == "periodic_checkpoint":
        per = rng.uniform(7, 9); ph = rng.uniform(0, per)
        on = ((t + ph) % per) < (200e6 * scale / CAP)
        f[on] = CAP * DT * 1.5
    elif name == "video_streaming":
        fr = ((t * 30) % 1) < 0.08
        r[fr] = 8e6 / 8 / 30 / (0.08 / 30) * DT * scale
        r[((t % 2) < 0.03)] += CAP * DT * 1.2
    elif name == "web_serving":
        k = rng.poisson(150 * scale * DT, n)
        r += k * rng.lognormal(10, 1.1, n)
    elif name == "database_queries":
        k = rng.poisson(400 * scale * DT, n)
        r += k * rng.choice([300, 300, 300, 300, 200_000 * 0.05], n)
        f += k * 200
    elif name in ("ml_allreduce", "parameter_server", "mapreduce_shuffle"):
        per = {"ml_allreduce": 1.6, "parameter_server": 2.3, "mapreduce_shuffle": 6}[name]
        busy = {"ml_allreduce": 1.1, "parameter_server": 1.7, "mapreduce_shuffle": 3.5}[name]
        ph = rng.uniform(0, per)
        on = ((t + ph) % per) > (per - busy)
        f[on] = CAP * DT * 1.2
        if name != "parameter_server":
            r[on] = CAP * DT * 1.2
        else:
            r[((t + ph) % per) > (per - busy / 2)] = CAP * DT * 1.2
    elif name == "log_aggregation":
        f += rng.poisson(1000 * scale * DT, n) * 200
    elif name == "voip":
        f += 30 * 50 * 172 * DT * scale; r += 30 * 50 * 172 * DT * scale
    elif name == "storage_replication":
        per = 4; ph = rng.uniform(0, per)
        on = ((t + ph) % per) < (120e6 * scale / CAP)
        f[on] = CAP * DT * 1.4
    return f, r


def queue(load, rng):
    q = np.zeros(len(load)); b = 0.0
    for i, x in enumerate(load):
        b = min(max(b + x - CAP * DT, 0.0), BUF)
        q[i] = b
    return q / CAP * 1e3 + rng.exponential(0.02, len(load))  # ms


def make_trace(name, T, rate, rng, scale=1.0):
    f, r = offered_load(name, T, rng, scale)
    qf, qr = queue(f, rng), queue(r, rng)
    n = rng.poisson(rate * T)
    ts = np.sort(rng.uniform(0, T, n))
    i = np.minimum((ts / DT).astype(int), len(qf) - 1)
    off = rng.uniform(-5, 5)                 # clock offset (ms)
    base = 0.15
    t_send = ts * 1e9 + 1.7e18
    t_refl = t_send + (base + qf[i] + off) * 1e6
    t_recv = t_refl + (base + qr[i] - off) * 1e6
    lost = (qf[i] > 19.5) & (rng.random(n) < 0.3)
    t_refl[lost] = np.nan; t_recv[lost] = np.nan
    return t_send, t_refl, t_recv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="synth")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--seconds", type=int, default=60)
    ap.add_argument("--rate", type=float, default=500)
    ap.add_argument("--scale", type=float, default=1.0, help="intensity multiplier")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = os.path.join(HERE, "data", a.tag)
    os.makedirs(os.path.join(out, "raw"), exist_ok=True)
    with open(os.path.join(out, "metadata.csv"), "w", newline="") as mf:
        w = csv.writer(mf)
        w.writerow(["run_id", "label", "background", "intensity", "rep", "seed", "trunk_mode",
                    "start_unix", "probe_seconds", "probe_rate", "sent", "echoed", "file"])
        for name in WORKLOADS:
            for rep in range(a.runs):
                ts, tf, tr = make_trace(name, a.seconds, a.rate, rng, a.scale)
                rid = f"{name}_{rep:03d}"
                with open(os.path.join(out, "raw", rid + ".csv"), "w", newline="") as f:
                    cw = csv.writer(f)
                    cw.writerow(["seq", "t_send", "t_refl", "t_recv"])
                    for k in range(len(ts)):
                        cw.writerow([k, int(ts[k]),
                                     "" if np.isnan(tf[k]) else int(tf[k]),
                                     "" if np.isnan(tr[k]) else int(tr[k])])
                w.writerow([rid, name, "", "synthetic", rep, 0, "droptail", 0, a.seconds,
                            a.rate, len(ts), int(np.isfinite(tr).sum()), f"raw/{rid}.csv"])
        print(f"[synth] wrote {len(WORKLOADS)*a.runs} runs to {out}")


if __name__ == "__main__":
    main()
