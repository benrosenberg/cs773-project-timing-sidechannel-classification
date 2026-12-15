#!/usr/bin/env python3
"""
padder.py - dummy cover traffic for the victim-side padding defense.

    python3 padder.py sink --port 9999
    python3 padder.py send --dst 10.2.1.2 --port 9999 --mbps 50

The sender offers MORE than the shaping cap; the low-priority tc class drops the
excess, so the dummy flow exactly fills whatever capacity real traffic leaves.
Kept separate from victimgen.py so that per-run cleanup never stops it.
"""
import argparse
import socket
import time


def sink(port):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
    s.bind(("0.0.0.0", port))
    while True:
        s.recv(65535)


def send(dst, port, mbps, size):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    pkt = bytes(size)
    gap = size * 8 / (mbps * 1e6)
    nxt = time.perf_counter()
    while True:
        try:
            s.sendto(pkt, (dst, port))
        except OSError:          # ENOBUFS when the tc class is full: expected
            pass
        nxt += gap
        d = nxt - time.perf_counter()
        if d > 0.0005:
            time.sleep(d - 0.0002)
        elif d < -0.05:          # fell far behind: resynchronise
            nxt = time.perf_counter()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("role", choices=["send", "sink"])
    ap.add_argument("--dst")
    ap.add_argument("--port", type=int, default=9999)
    ap.add_argument("--mbps", type=float, default=50)
    ap.add_argument("--size", type=int, default=1400)
    a = ap.parse_args()
    if a.role == "sink":
        sink(a.port)
    else:
        send(a.dst, a.port, a.mbps, a.size)


if __name__ == "__main__":
    main()
