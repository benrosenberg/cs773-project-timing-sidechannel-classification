#!/usr/bin/env python3
"""
Configure the slice after create_slice.py:
  1. data-plane IP addresses and static routes; IP forwarding on sw-a / sw-b
  2. packages per role (iperf3, nginx, postgresql, rsync, chrony, ...)
  3. upload the project tools to every node
  4. start services: postgres + rsyncd (worker1), nginx + rsyncd (worker2),
     probe reflector (observer2)
  5. trunk queueing on both switches (configure_trunk.sh)
  6. connectivity check

    python3 fabslice/setup_nodes.py                 # everything
    python3 fabslice/setup_nodes.py --step trunk --trunk-mode fq
    python3 fabslice/setup_nodes.py --step check
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import config as C  # noqa: E402
from common import HERE, get_slice, iface_name, run, run_parallel  # noqa: E402

NAT64 = ("sudo sed -i '/^nameserver/d' /etc/resolv.conf && "
         "printf 'nameserver 2a00:1098:2c::1\\nnameserver 2a01:4f8:c2c:123f::1\\n"
         "nameserver 2a00:1098:2b::1\\n' | sudo tee -a /etc/resolv.conf >/dev/null")

PKGS = {
    "switch": "ethtool iproute2",
    # pgbench ships with the postgresql server package on Ubuntu; its service is disabled below
    "victim": "iperf3 rsync postgresql python3-numpy bc chrony curl",
    "worker": "iperf3 rsync nginx postgresql postgresql-contrib python3-numpy chrony",
    "observer": "python3-numpy python3-pandas python3-scipy python3-sklearn python3-joblib chrony",
}

TOOLS = ["workloads/victimgen.py", "workloads/replicate.sh", "workloads/db_range.sql",
         "workloads/victim_defense.sh", "workloads/padder.py",
         "switch/configure_trunk.sh", "observer/probe.py", "observer/live_infer.py",
         "analysis/features.py", "config.py"]


def step_network(s):
    for net, (a, ipa, b, ipb, plen) in C.LINKS.items():
        for n, ip in ((a, ipa), (b, ipb)):
            node = s.get_node(n)
            dev = iface_name(node, net)
            run(node, f"sudo ip addr flush dev {dev}; sudo ip addr add {ip}/{plen} dev {dev}; "
                      f"sudo ip link set {dev} up")
            print(f"[net] {n:10s} {dev:8s} {ip}/{plen}  ({net})")
    for n, gw in C.GATEWAY.items():
        run(s.get_node(n), f"sudo ip route replace 10.0.0.0/8 via {gw}")
    fwd = ("sudo sysctl -qw net.ipv4.ip_forward=1 net.ipv4.conf.all.rp_filter=0 "
           "net.ipv4.conf.default.rp_filter=0")
    run(s.get_node("sw-a"), fwd + "; sudo ip route replace 10.2.0.0/16 via 10.100.0.2")
    run(s.get_node("sw-b"), fwd + "; sudo ip route replace 10.1.0.0/16 via 10.100.0.1")
    print("[net] routes + forwarding configured")


def step_packages(s):
    jobs = []
    for n, (role, *_rest) in C.NODES.items():
        node = s.get_node(n)
        pre = NAT64 + " && " if ":" in str(node.get_management_ip()) else ""
        jobs.append((node, pre + "sudo DEBIAN_FRONTEND=noninteractive apt-get update -q && "
                     f"sudo DEBIAN_FRONTEND=noninteractive apt-get install -yq {PKGS[role]}"))
    run_parallel(jobs)
    run(s.get_node("victim"), "sudo systemctl disable --now postgresql >/dev/null 2>&1; true")
    print("[pkg] packages installed")


def step_upload(s):
    for n in C.NODES:
        node = s.get_node(n)
        run(node, f"mkdir -p {C.REMOTE_DIR}")
        for t in TOOLS:
            node.upload_file(os.path.join(HERE, t), f"{C.REMOTE_DIR}/{os.path.basename(t)}")
        run(node, f"chmod +x {C.REMOTE_DIR}/*.sh {C.REMOTE_DIR}/*.py")
    print("[upload] tools uploaded to", C.REMOTE_DIR)


# rsync daemon as Ubuntu's systemd service (persistent; restarts on failure)
RSYNCD = ("printf 'uid = root\\ngid = root\\nuse chroot = no\\nmax connections = 16\\n"
          "[rep]\\npath = /srv/rep\\nread only = no\\n' | sudo tee /etc/rsyncd.conf >/dev/null && "
          "sudo mkdir -p /srv/rep && sudo pkill -x rsync; sudo systemctl enable rsync >/dev/null 2>&1; "
          "sudo systemctl restart rsync")

POSTGRES = r"""
PG=$(ls -d /etc/postgresql/*/main | head -1)
sudo sed -i "s/^#\?listen_addresses.*/listen_addresses = '*'/" $PG/postgresql.conf
sudo sed -i "s/^max_connections.*/max_connections = 200/" $PG/postgresql.conf
echo "host all all 10.0.0.0/8 trust" | sudo tee -a $PG/pg_hba.conf >/dev/null
sudo systemctl restart postgresql
sudo -u postgres dropdb --if-exists pgb
sudo -u postgres createdb pgb
sudo -u postgres pgbench -i -q -s 50 pgb
"""

NGINX_OBJECTS = r"""
sudo mkdir -p /var/www/html/f
sudo python3 - <<'EOF'
import random, os
rng = random.Random(42)
for i in range(200):
    size = int(min(400_000, max(2_000, rng.lognormvariate(10.0, 1.1))))
    with open(f"/var/www/html/f/{i}.bin", "wb") as f:
        f.write(os.urandom(size))
EOF
sudo sed -i 's/keepalive_timeout.*/keepalive_timeout 120; keepalive_requests 100000;/' /etc/nginx/nginx.conf
sudo systemctl restart nginx
"""

# stop and start are separate commands (see collect.start_reflector)
REFLECTOR_STOP = "pkill -f '[p]robe.py reflect'; true"
REFLECTOR = (f"setsid nohup python3 {C.REMOTE_DIR}/probe.py reflect --port {C.PROBE_PORT} "
             f"< /dev/null > /tmp/reflector.log 2>&1 &")


def step_services(s):
    w1, w2, o2 = s.get_node("worker1"), s.get_node("worker2"), s.get_node("observer2")
    run_parallel([(w1, POSTGRES + "\n" + RSYNCD), (w2, NGINX_OBJECTS + "\n" + RSYNCD)])
    run(o2, REFLECTOR_STOP)
    run(o2, REFLECTOR)
    # victim needs passwordless postgres client env
    run(s.get_node("victim"), "echo 'export PGUSER=postgres' >> ~/.bashrc")
    print("[svc] postgres/rsyncd on worker1, nginx/rsyncd on worker2, reflector on observer2")


def step_trunk(s, mode):
    for sw in ("sw-a", "sw-b"):
        node = s.get_node(sw)
        dev = iface_name(node, "net-trunk")
        out, _ = run(node, f"sudo bash {C.REMOTE_DIR}/configure_trunk.sh {dev} {mode} "
                           f"{C.TRUNK_RATE} {C.TRUNK_BUFFER_BYTES}", quiet=True)
        print(f"[trunk] {sw} {dev}: {out.strip().splitlines()[0] if out else ''}")


def step_check(s):
    o1 = s.get_node("observer1")
    v = s.get_node("victim")
    W1, W2 = C.IP["worker1"], C.IP["worker2"]
    checks = [  # (name, command run on the victim, text expected in a healthy answer)
        ("pgbench on victim", "pgbench --version 2>&1", "pgbench"),
        ("postgres on worker1",
         f"psql -h {W1} -U postgres -d pgb -tAc 'select count(*) from pgbench_branches' 2>&1", "50"),
        ("rsyncd on worker1", f"rsync rsync://{W1}/ 2>&1 | head -1", "rep"),
        ("rsyncd on worker2", f"rsync rsync://{W2}/ 2>&1 | head -1", "rep"),
        ("nginx on worker2", f"curl -s -o /dev/null -w '%{{http_code}}' http://{W2}/f/0.bin", "200"),
    ]
    ok_all = True
    for name, cmd, expect in checks:
        out, err = run(v, cmd)
        res = (out or err or "").strip().splitlines()
        res = res[0] if res else "(no output)"
        ok = expect in res
        ok_all &= ok
        print(f"[check] {'OK  ' if ok else 'FAIL'} {name:22s} {res}")
    if not ok_all:
        print("[check] !! a victim-tenant service is not working: fix before collecting")
    for n, ip in C.IP.items():
        out, _ = run(o1, f"ping -c 3 -q {ip} | tail -1")
        print(f"[check] observer1 -> {n:10s} {ip:10s} {out.strip()}")
    out, _ = run(s.get_node("victim"), f"ping -c 3 -q {C.IP['worker1']} | tail -1")
    print(f"[check] victim -> worker1 {out.strip()}")
    out, _ = run(o1, f"python3 {C.REMOTE_DIR}/probe.py send --dst {C.IP['observer2']} "
                     f"--duration 3 --out /tmp/probe_check.csv")
    print("[check]", out.strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["all", "network", "packages", "upload", "services",
                                       "trunk", "check"], default="all")
    ap.add_argument("--trunk-mode", default="droptail",
                    choices=["droptail", "fq", "tenant", "tenant-borrow", "none"])
    a = ap.parse_args()
    s = get_slice()
    steps = ["network", "packages", "upload", "services", "trunk", "check"] \
        if a.step == "all" else [a.step]
    for st in steps:
        if st == "trunk":
            step_trunk(s, a.trunk_mode)
        else:
            globals()[f"step_{st}"](s)


if __name__ == "__main__":
    main()
