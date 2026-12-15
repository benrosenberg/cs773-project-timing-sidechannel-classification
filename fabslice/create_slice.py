#!/usr/bin/env python3
"""
Create the FABRIC slice described in config.py.

Run from the FABRIC JupyterHub (terminal or a notebook cell: %run fabslice/create_slice.py).
Requires fabrictestbed-extensions (preinstalled on the JupyterHub).

    python3 fabslice/create_slice.py            # create (or reuse) the slice
    python3 fabslice/create_slice.py --renew 3  # renew for 3 days
    python3 fabslice/create_slice.py --delete   # delete when you are done
"""
import argparse
import datetime
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import config as C  # noqa: E402

from fabrictestbed_extensions.fablib.fablib import FablibManager  # noqa: E402


def pick_site(fablib):
    if C.SITE:
        return C.SITE
    total_cores = sum(n[2] for n in C.NODES.values())
    nics = sum(1 for l in C.LINKS.values() for _ in (0, 1))
    site = fablib.get_random_site(filter_function=lambda s: (
        s["cores_available"] > total_cores + 4 and s["nic_basic_available"] > nics + 2))
    print(f"[create] picked site {site}")
    return site


def build(fablib):
    site = pick_site(fablib)
    s = fablib.new_slice(name=C.SLICE_NAME)
    nodes = {}
    for name, (role, rack, cores, ram, disk) in C.NODES.items():
        nodes[name] = s.add_node(name=name, site=site, cores=cores, ram=ram,
                                 disk=disk, image=C.IMAGE)
    for net, (a, _, b, _, _) in C.LINKS.items():
        ia = nodes[a].add_component(model="NIC_Basic", name=f"nic-{net}").get_interfaces()[0]
        ib = nodes[b].add_component(model="NIC_Basic", name=f"nic-{net}").get_interfaces()[0]
        s.add_l2network(name=net, interfaces=[ia, ib])
    print("[create] submitting slice (this takes several minutes)...")
    s.submit()
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delete", action="store_true")
    ap.add_argument("--renew", type=int, default=0, help="renew for N days")
    args = ap.parse_args()

    fablib = FablibManager()
    try:
        s = fablib.get_slice(name=C.SLICE_NAME)
        exists = True
    except Exception:
        s, exists = None, False

    if args.delete:
        if exists:
            s.delete()
            print("[create] slice deleted")
        return
    if args.renew:
        end = (datetime.datetime.now(datetime.timezone.utc)
               + datetime.timedelta(days=args.renew)).strftime("%Y-%m-%d %H:%M:%S %z")
        s.renew(end)
        print(f"[create] renewed until {end}")
        return

    if not exists:
        s = build(fablib)
    s.wait_ssh(progress=True)
    print(f"[create] slice state: {s.get_state()}")
    s.list_nodes()
    s.list_interfaces()


if __name__ == "__main__":
    main()
