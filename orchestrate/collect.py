#!/usr/bin/env python3
"""
Automated, labeled data collection.

For every run the orchestrator (the experimenter, NOT the observer):
  1. starts the chosen workload on the victim-tenant nodes,
  2. after a warm-up, starts probe.py on observer1 for --probe-seconds,
  3. stops everything, downloads the probe trace from observer1,
  4. writes the label (taken from its own schedule) into metadata.csv.

The label is known only to the orchestrator; the probe trace contains nothing
but the observer's own probe timestamps.

Examples
  python3 orchestrate/collect.py --tag base --runs 20                # main dataset
  python3 orchestrate/collect.py --tag int_low --runs 8 --intensity low
  python3 orchestrate/collect.py --tag int_high --runs 8 --intensity high
  python3 orchestrate/collect.py --tag mixed --runs 8 --background   # + random 2nd workload
  python3 orchestrate/collect.py --tag def_tenant --runs 10 --trunk-mode tenant
  python3 orchestrate/collect.py --tag def_vpad --runs 10 --victim-defense pad

Re-running with the same --tag resumes (finished runs are skipped).
Run it inside `screen` on the JupyterHub so it survives logouts.
"""
import argparse
import csv
import gzip
import os
import shutil
import random
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import config as C  # noqa: E402
from common import HERE, get_slice, iface_name, run, run_parallel  # noqa: E402
from workloads.catalog import WORKLOADS  # noqa: E402
from orchestrate import victim_defense  # noqa: E402

WARMUP = 5      # s between workload start and probe start
TAIL = 3        # s workload keeps running after the probe window

# NB: "[v]ictimgen" etc. so the pattern does not match the shell running this command
KILL = ("pkill -f '[v]ictimgen.py'; pkill -x iperf3; pkill -x pgbench; pkill -f '[r]eplicate.sh'; "
        "pkill -x rsync -U $(id -u); rm -rf /tmp/sc-store; true")

META_FIELDS = ["run_id", "label", "background", "intensity", "rep", "seed", "trunk_mode",
               "victim_defense",
               "start_unix", "probe_seconds", "probe_rate", "sent", "echoed", "file"]


def render(cmd, D, seed, params):
    fmt = dict(D=int(D), DS=int(D) + 4, SEED=seed, SC=C.REMOTE_DIR,
               V=C.IP["victim"], W1=C.IP["worker1"], W2=C.IP["worker2"], **params)
    return cmd.format(**fmt)


def workload_jobs(nodes, name, D, seed, intensity, tagname):
    w = WORKLOADS[name]
    params = w["intensity"][intensity]
    jobs = []
    for node, cmd, delay in w["steps"]:
        c = render(cmd, D, seed, params)
        jobs.append((nodes[node],
                     f"sleep {delay}; cd {C.REMOTE_DIR} && PGUSER=postgres {c} "
                     f"> /tmp/wl_{tagname}_{node}.log 2>&1; true"))
    return jobs


def start_reflector(nodes, restart=False):
    """Check and start in SEPARATE commands: a shell whose command line contains
    'probe.py reflect' would otherwise match its own pgrep/pkill."""
    o2 = nodes["observer2"]
    if restart:
        run(o2, "pkill -f '[p]robe.py reflect'; sleep 1")
    out, _ = run(o2, "pgrep -f '[p]robe.py reflect' >/dev/null && echo RUNNING || echo STOPPED")
    if "RUNNING" not in out:
        run(o2, f"setsid nohup python3 {C.REMOTE_DIR}/probe.py reflect --port {C.PROBE_PORT} "
                f"< /dev/null > /tmp/reflector.log 2>&1 &")


def preflight(nodes):
    """2 s test probe before any run: refuse to collect if probes do not come back."""
    for attempt in range(2):
        start_reflector(nodes, restart=attempt > 0)
        time.sleep(1)
        out, _ = run(nodes["observer1"], f"python3 {C.REMOTE_DIR}/probe.py send --dst {C.IP['observer2']} "
                                         f"--port {C.PROBE_PORT} --duration 2 --out /tmp/preflight.csv")
        try:
            echoed = int(out.split("echoed ")[1].split(",")[0])
        except (IndexError, ValueError):
            echoed = 0
        print(f"[collect] preflight probe: {out.strip()}", flush=True)
        if echoed > 0:
            return
    log, _ = run(nodes["observer2"], "tail -5 /tmp/reflector.log; pgrep -af '[p]robe.py'")
    raise RuntimeError("probes are not echoed by observer2; reflector log / processes:\n" + log)


def load_done(meta_path):
    if not os.path.exists(meta_path):
        return set()
    with open(meta_path) as f:
        return {r["run_id"] for r in csv.DictReader(f)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help="dataset name (subfolder of data/)")
    ap.add_argument("--runs", type=int, default=20, help="runs per workload")
    ap.add_argument("--workloads", default="all", help="comma list or 'all'")
    ap.add_argument("--intensity", default="med", help="low|med|high|random")
    ap.add_argument("--probe-seconds", type=int, default=40)
    ap.add_argument("--probe-rate", type=float, default=C.PROBE_RATE_PPS)
    ap.add_argument("--background", action="store_true",
                    help="also run a random *other* workload at low intensity (label = primary)")
    ap.add_argument("--trunk-mode", default="droptail",
                    choices=["droptail", "fq", "tenant", "tenant-borrow"])
    ap.add_argument("--victim-defense", default="none", choices=list(victim_defense.MODES),
                    help="defense run by the victim tenant on its own machines")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)

    names = list(WORKLOADS) if a.workloads == "all" else a.workloads.split(",")
    out_dir = os.path.join(HERE, "data", a.tag)
    raw_dir = os.path.join(out_dir, "raw")
    log_dir = os.path.join(out_dir, "logs")          # workload output = work done (defense cost)
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    meta_path = os.path.join(out_dir, "metadata.csv")
    done = load_done(meta_path)

    s = get_slice()
    nodes = {n: s.get_node(n) for n in C.NODES}
    o1 = nodes["observer1"]

    # make sure trunk is in the requested mode and the reflector is alive
    for sw in ("sw-a", "sw-b"):
        dev = iface_name(nodes[sw], "net-trunk")
        run(nodes[sw], f"sudo bash {C.REMOTE_DIR}/configure_trunk.sh {dev} {a.trunk_mode} "
                       f"{C.TRUNK_RATE} {C.TRUNK_BUFFER_BYTES}")
    victim_defense.apply(nodes, a.victim_defense)   # always set explicitly ('none' clears it)
    preflight(nodes)

    rng = random.Random(a.seed)
    schedule = [(n, r) for n in names for r in range(a.runs)]
    rng.shuffle(schedule)                     # interleave classes to avoid time-of-day bias
    todo = [(n, r) for n, r in schedule if f"{n}_{r:03d}" not in done]
    print(f"[collect] {len(todo)} runs to do ({len(done)} already done) -> {out_dir}")
    est = len(todo) * (a.probe_seconds + WARMUP + TAIL + 14) / 3600
    print(f"[collect] estimated time: {est:.1f} h")

    new_file = not os.path.exists(meta_path)
    mf = open(meta_path, "a", newline="")
    mw = csv.DictWriter(mf, fieldnames=META_FIELDS)
    if new_file:
        mw.writeheader()

    for i, (name, rep) in enumerate(todo):
        free_mb = shutil.disk_usage(out_dir).free / 1e6
        if free_mb < 50:
            raise RuntimeError(f"only {free_mb:.0f} MB free in {out_dir}: stopping before the disk "
                               "fills (finished runs are saved; free space and resume)")
        run_id = f"{name}_{rep:03d}"
        seed = rng.randrange(1 << 30)
        inten = rng.choice(["low", "med", "high"]) if a.intensity == "random" else a.intensity
        D = a.probe_seconds + WARMUP + TAIL
        jobs = workload_jobs(nodes, name, D, seed, inten, "p")
        bg = ""
        if a.background and name != "idle":     # idle stays truly idle
            bg = rng.choice([n for n in WORKLOADS if n not in (name, "idle")])
            jobs += workload_jobs(nodes, bg, D, seed + 1, "low", "b")
        remote_csv = f"/tmp/probe_{run_id}.csv"
        probe_cmd = (f"sleep {WARMUP}; python3 {C.REMOTE_DIR}/probe.py send --dst {C.IP['observer2']} "
                     f"--port {C.PROBE_PORT} --rate {a.probe_rate} --duration {a.probe_seconds} "
                     f"--seed {seed} --out {remote_csv}")
        t_start = time.time()
        print(f"[{i+1}/{len(todo)}] {run_id} intensity={inten} bg={bg or '-'}", flush=True)

        res = {}

        def do_probe():
            res["probe"] = run(o1, probe_cmd)
        pt = threading.Thread(target=do_probe)
        pt.start()
        if jobs:
            run_parallel(jobs)
        pt.join()
        # keep each participating node's workload output (work completed in the run)
        for wn in sorted({st[0] for st in WORKLOADS[name]["steps"]}):
            try:
                txt, _ = run(nodes[wn], f"cat /tmp/wl_p_{wn}.log 2>/dev/null | tail -n 40")
                with open(os.path.join(log_dir, f"{run_id}__{wn}.log"), "w") as lf:
                    lf.write(txt or "")
            except Exception as e:  # noqa: BLE001
                print("   ! log fetch failed:", e)
        run_parallel([(nodes[n], KILL) for n in C.VICTIM_TENANT])

        out = (res.get("probe") or ("", ""))[0]
        sent = echoed = ""
        try:
            parts = out.split("sent ")[1].split(",")
            sent = int(parts[0]); echoed = int(parts[1].split()[1])
        except (IndexError, ValueError):
            print("   ! could not parse probe output:", out.strip()[:200])
        local = os.path.join(raw_dir, f"{run_id}.csv")
        try:
            o1.download_file(local, remote_csv)
            # compress (~3.6x smaller); the analysis reads raw/<run>.csv.gz transparently
            with open(local, "rb") as fi, gzip.open(local + ".gz", "wb") as fo:
                shutil.copyfileobj(fi, fo)
            os.remove(local)
            run(o1, f"rm -f {remote_csv}")
        except Exception as e:  # noqa: BLE001
            print("   ! download failed:", e)
            for f in (local, local + ".gz"):       # never leave a partial trace behind
                if os.path.exists(f):
                    os.remove(f)
            continue
        mw.writerow(dict(run_id=run_id, label=name, background=bg, intensity=inten, rep=rep,
                         seed=seed, trunk_mode=a.trunk_mode,
                         victim_defense=a.victim_defense, start_unix=f"{t_start:.0f}",
                         probe_seconds=a.probe_seconds, probe_rate=a.probe_rate,
                         sent=sent, echoed=echoed, file=f"raw/{run_id}.csv"))
        mf.flush()
        print(f"   done in {time.time()-t_start:.0f}s  sent={sent} echoed={echoed}", flush=True)
        time.sleep(2)                          # let queues drain between runs
    mf.close()
    if a.victim_defense != "none":
        victim_defense.apply(nodes, "none")          # leave the victim undefended afterwards
    print("[collect] finished")


if __name__ == "__main__":
    main()
