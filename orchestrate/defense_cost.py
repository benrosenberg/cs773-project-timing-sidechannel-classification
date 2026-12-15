#!/usr/bin/env python3
"""
Measure what each trunk queueing discipline costs the tenants.

For every mode we measure, with iperf3 (JSON output):
  victim_alone_mbps    victim bulk TCP throughput when the observer is idle
  victim_shared_mbps   victim throughput while the observer also runs bulk TCP
  observer_shared_mbps observer throughput in the same contest
  victim_rtt_ms        median RTT of victim's own small pings while its bulk flow runs
                       (bufferbloat / latency cost)

    python3 orchestrate/defense_cost.py --modes none,switch-tenant,victim-shape,victim-pad

Mode names: none | switch-<fq|tenant|tenant-borrow> | victim-<shape|pad>
Writes results/defense_cost.csv (merged into the defense experiment plot).
The trunk is left in 'droptail' mode and the victim defense removed afterwards.
(Work completed by each workload under each defense is analysed separately from the
collection logs: analysis/experiments.py workcost.)
"""
import argparse
import json
import os
import re
import sys
import threading

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import config as C  # noqa: E402
from common import HERE, get_slice, iface_name, run  # noqa: E402
from orchestrate import victim_defense  # noqa: E402


def iperf_mbps(out):
    try:
        return json.loads(out)["end"]["sum_received"]["bits_per_second"] / 1e6
    except (ValueError, KeyError):
        return float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="none,switch-tenant,victim-shape,victim-pad")
    ap.add_argument("--seconds", type=int, default=20)
    a = ap.parse_args(argv)
    s = get_slice()
    n = {k: s.get_node(k) for k in C.NODES}
    T = a.seconds
    rows = []
    run(n["worker1"], "pkill -x iperf3; nohup iperf3 -s -p 5301 > /dev/null 2>&1 &")
    run(n["observer2"], "pkill -x iperf3; nohup iperf3 -s -p 5302 > /dev/null 2>&1 &")
    for mode in a.modes.split(","):
        trunk = mode.split("switch-", 1)[1] if mode.startswith("switch-") else "droptail"
        vdef = mode.split("victim-", 1)[1] if mode.startswith("victim-") else "none"
        for sw in ("sw-a", "sw-b"):
            dev = iface_name(n[sw], "net-trunk")
            run(n[sw], f"sudo bash {C.REMOTE_DIR}/configure_trunk.sh {dev} {trunk} "
                       f"{C.TRUNK_RATE} {C.TRUNK_BUFFER_BYTES}")
        victim_defense.apply(n, vdef)
        alone, _ = run(n["victim"], f"iperf3 -c {C.IP['worker1']} -p 5301 -t {T} -J")
        res = {}

        def v():
            res["v"] = run(n["victim"], f"iperf3 -c {C.IP['worker1']} -p 5301 -t {T} -J")[0]

        def o():
            res["o"] = run(n["observer1"], f"iperf3 -c {C.IP['observer2']} -p 5302 -t {T} -J")[0]

        def pg():
            res["p"] = run(n["victim"], f"sleep 3; sudo ping -i 0.05 -c {int((T-6)/0.05)} -q "
                                        f"{C.IP['worker1']}")[0]
        ths = [threading.Thread(target=f) for f in (v, o)]
        [t.start() for t in ths]; [t.join() for t in ths]
        # latency under the victim's own load
        ths = [threading.Thread(target=f) for f in (v, pg)]
        [t.start() for t in ths]; [t.join() for t in ths]
        m = re.search(r"= [\d.]+/([\d.]+)/", res.get("p", ""))
        rows.append(dict(defense=mode, victim_alone_mbps=iperf_mbps(alone),
                         victim_shared_mbps=iperf_mbps(res.get("v", "")),
                         observer_shared_mbps=iperf_mbps(res.get("o", "")),
                         victim_rtt_ms=float(m.group(1)) if m else float("nan")))
        print(rows[-1], flush=True)
    for sw in ("sw-a", "sw-b"):
        dev = iface_name(n[sw], "net-trunk")
        run(n[sw], f"sudo bash {C.REMOTE_DIR}/configure_trunk.sh {dev} droptail "
                   f"{C.TRUNK_RATE} {C.TRUNK_BUFFER_BYTES}")
    victim_defense.apply(n, "none")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    import pandas as pd
    pd.DataFrame(rows).to_csv(os.path.join(HERE, "results", "defense_cost.csv"), index=False)
    print("[cost] wrote results/defense_cost.csv")


if __name__ == "__main__":
    main()
