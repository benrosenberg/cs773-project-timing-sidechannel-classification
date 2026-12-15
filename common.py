"""Small helpers around fablib shared by the setup / collection scripts."""
import concurrent.futures as cf
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import config as C  # noqa: E402

_fablib = None


def fablib():
    global _fablib
    if _fablib is None:
        from fabrictestbed_extensions.fablib.fablib import FablibManager
        _fablib = FablibManager()
    return _fablib


def get_slice():
    return fablib().get_slice(name=C.SLICE_NAME)


def iface_name(node, net):
    """OS device name of `node`'s interface on L2 network `net`."""
    return node.get_interface(network_name=net).get_device_name()


def run(node, cmd, quiet=True):
    """Run a command on a node; returns (stdout, stderr)."""
    return node.execute(cmd, quiet=quiet)


def run_parallel(jobs, quiet=True):
    """jobs: list of (node, cmd). Runs all concurrently, returns list of results."""
    with cf.ThreadPoolExecutor(max_workers=max(1, len(jobs))) as ex:
        futs = [ex.submit(n.execute, c, quiet=quiet) for n, c in jobs]
        return [f.result() for f in futs]
