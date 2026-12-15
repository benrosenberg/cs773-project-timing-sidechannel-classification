r"""
Shared configuration for the FABRIC shared-switch side-channel project.

Topology (two-switch "leaf" design, one shared, shaped trunk):

        RACK A                                   RACK B
   victim  ----\                         /----  worker1
                sw-a ====== trunk ====== sw-b ---  worker2
   observer1 --/      (100 Mbit, drop-tail)  \----  observer2

Every victim<->worker flow and every observer probe crosses the trunk, so they
share the same egress queues on sw-a (A->B) and sw-b (B->A).
"""

SLICE_NAME = "Project-Rosenberg"
SITE = None            # e.g. "TACC"; None = pick a random site with enough resources
IMAGE = "default_ubuntu_22"

# name: (role, rack, cores, ram_GB, disk_GB)
NODES = {
    "sw-a":      ("switch", "A", 2, 8, 10),
    "sw-b":      ("switch", "B", 2, 8, 10),
    "victim":    ("victim", "A", 2, 8, 10),
    "worker1":   ("worker", "B", 2, 8, 10),
    "worker2":   ("worker", "B", 2, 8, 10),
    "observer1": ("observer", "A", 2, 8, 10),
    "observer2": ("observer", "B", 2, 8, 10),
}

# L2 links: net_name -> (nodeX, ipX, nodeY, ipY, prefixlen)
LINKS = {
    "net-trunk": ("sw-a", "10.100.0.1", "sw-b", "10.100.0.2", 24),
    "net-victim": ("victim", "10.1.1.2", "sw-a", "10.1.1.1", 24),
    "net-obs1": ("observer1", "10.1.2.2", "sw-a", "10.1.2.1", 24),
    "net-w1": ("worker1", "10.2.1.2", "sw-b", "10.2.1.1", 24),
    "net-w2": ("worker2", "10.2.2.2", "sw-b", "10.2.2.1", 24),
    "net-obs2": ("observer2", "10.2.3.2", "sw-b", "10.2.3.1", 24),
}

# Host data-plane addresses (used by workloads and probes)
IP = {
    "victim": "10.1.1.2",
    "observer1": "10.1.2.2",
    "worker1": "10.2.1.2",
    "worker2": "10.2.2.2",
    "observer2": "10.2.3.2",
}
GATEWAY = {"victim": "10.1.1.1", "observer1": "10.1.2.1",
           "worker1": "10.2.1.1", "worker2": "10.2.2.1", "observer2": "10.2.3.1"}

# Trunk shaping (applied on egress of the trunk interface of BOTH switches)
TRUNK_RATE = "100mbit"
TRUNK_BUFFER_BYTES = 250_000          # ~20 ms of buffering at 100 Mbit/s (drop-tail)
ACCESS_DELAY = "0.5ms"                # small netem delay on access links (optional)

REMOTE_DIR = "/home/ubuntu/sc"        # where tools are uploaded on every node
VICTIM_TENANT = ["victim", "worker1", "worker2"]
OBSERVER_TENANT = ["observer1", "observer2"]

# Probe defaults
PROBE_PORT = 7000
PROBE_RATE_PPS = 500
PROBE_SIZE = 64

# Victim-side defenses (run by the victim tenant on its own machines).
# Cross-trunk traffic of each machine is capped at `rate`; with padding, dummy
# UDP to `pad_to` fills the cap so each machine always emits exactly `rate`.
# A->B total = 40 Mbit/s (victim); B->A total = 40 Mbit/s (worker1 + worker2).
VICTIM_DEFENSE = {
    "victim":  {"net": "net-victim", "rate": "40mbit", "dst": "10.2.0.0/16", "pad_to": "worker1"},
    "worker1": {"net": "net-w1",     "rate": "20mbit", "dst": "10.1.0.0/16", "pad_to": "victim"},
    "worker2": {"net": "net-w2",     "rate": "20mbit", "dst": "10.1.0.0/16", "pad_to": "victim"},
}
PAD_PORT = 9999
