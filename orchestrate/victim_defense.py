"""Apply / remove the victim-side defense on the victim tenant's machines."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import config as C  # noqa: E402
from common import iface_name, run_parallel  # noqa: E402

MODES = ("none", "shape", "pad")


def defense_name(trunk_mode, victim_defense):
    """One label per defense configuration, used in tables and plots."""
    vd = victim_defense or "none"
    if vd != "none":
        return f"victim-{vd}"
    if trunk_mode and trunk_mode != "droptail":
        return f"switch-{trunk_mode}"
    return "none"


def apply(nodes, mode):
    assert mode in MODES, mode
    jobs = []
    for n, d in C.VICTIM_DEFENSE.items():
        dev = iface_name(nodes[n], d["net"])
        jobs.append((nodes[n], f"pkill -f '[p]adder.py'; sudo bash {C.REMOTE_DIR}/victim_defense.sh "
                               f"{mode} {dev} {d['rate']} {d['dst']} {C.PAD_PORT}"))
    run_parallel(jobs)
    if mode == "pad":
        sinks = sorted({d["pad_to"] for d in C.VICTIM_DEFENSE.values()})
        run_parallel([(nodes[s], f"setsid nohup python3 {C.REMOTE_DIR}/padder.py sink --port {C.PAD_PORT} < /dev/null "
                                 f"> /tmp/padsink.log 2>&1 &") for s in sinks])
        jobs = []
        for n, d in C.VICTIM_DEFENSE.items():
            mbps = float(d["rate"].replace("mbit", "")) * 1.25      # offer more than the cap
            jobs.append((nodes[n], f"setsid nohup python3 {C.REMOTE_DIR}/padder.py send < /dev/null "
                                   f"--dst {C.IP[d['pad_to']]} --port {C.PAD_PORT} --mbps {mbps} "
                                   f"> /tmp/padder.log 2>&1 &"))
        run_parallel(jobs)
    print(f"[victim-defense] mode={mode}", flush=True)
