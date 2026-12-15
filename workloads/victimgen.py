#!/usr/bin/env python3
"""
victimgen.py - repeatable traffic generators for the victim tenant.

Each mode models the network behaviour of a real application class. All modes
take --duration (seconds) and stop by themselves; --seed makes runs repeatable.

Modes
  sink         TCP server that accepts any number of connections and discards data
  udpsink      UDP server that discards datagrams
  checkpoint   periodic large state dumps (TCP) with idle gaps
  video        constant-frame-rate UDP stream with GOP structure (I-frames every N s)
  voip         N concurrent G.711-like calls: 50 pkt/s, 172 B, both directions
  logs         Poisson stream of small log lines to a TCP collector
  allreduce    ring all-reduce (reduce-scatter + all-gather) between N ranks
  ps-server    parameter server: wait for all worker updates, broadcast model
  ps-worker    parameter-server worker: compute, push update, pull model
  shuffle      MapReduce-style: compute phase, then all-to-all exchange
  http         open-loop web clients (Poisson arrivals, Zipf objects) against nginx
"""
import argparse
import random
import socket
import struct
import threading
import time

CHUNK = 64 * 1024
ZEROS = bytes(CHUNK)


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


# ---------------------------------------------------------------- helpers
def send_bytes(sock, n):
    while n > 0:
        k = min(n, CHUNK)
        sock.sendall(ZEROS[:k])
        n -= k


def safe(fn):
    """Thread target wrapper: a peer closing at the end of a run is normal."""
    def w(*args):
        try:
            fn(*args)
        except (OSError, ConnectionError):
            pass
    return w


def recv_exact(sock, n):
    buf = bytearray(CHUNK)
    mv = memoryview(buf)
    while n > 0:
        k = sock.recv_into(mv, min(n, CHUNK))
        if k == 0:
            raise ConnectionError("peer closed")
        n -= k


def connect_retry(host, port, deadline, nodelay=False):
    while time.time() < deadline:
        try:
            s = socket.create_connection((host, port), timeout=5)
            s.settimeout(None)
            if nodelay:
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            return s
        except OSError:
            time.sleep(0.2)
    raise TimeoutError(f"could not connect to {host}:{port}")


def listener(port, host="0.0.0.0"):
    ls = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    ls.bind((host, port))
    ls.listen(64)
    return ls


def sleep_until(t):
    d = t - time.time()
    if d > 0:
        time.sleep(d)


# ---------------------------------------------------------------- sinks
def mode_sink(a):
    ls = listener(a.port)
    ls.settimeout(1.0)
    end = time.time() + a.duration
    total = [0]

    def drain(c):
        c.settimeout(2.0)
        buf = bytearray(CHUNK)
        try:
            while time.time() < end:
                try:
                    k = c.recv_into(buf)
                except socket.timeout:
                    continue
                if k == 0:
                    break
                total[0] += k
        except OSError:
            pass
        c.close()

    while time.time() < end:
        try:
            c, _ = ls.accept()
        except socket.timeout:
            continue
        threading.Thread(target=drain, args=(c,), daemon=True).start()
    log(f"sink:{a.port} received {total[0]/1e6:.1f} MB")


def mode_udpsink(a):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
    s.bind(("0.0.0.0", a.port))
    s.settimeout(1.0)
    end, n = time.time() + a.duration, 0
    while time.time() < end:
        try:
            n += len(s.recv(65535))
        except socket.timeout:
            pass
    log(f"udpsink:{a.port} received {n/1e6:.1f} MB")


# ---------------------------------------------------------------- checkpointing
def mode_checkpoint(a):
    rng = random.Random(a.seed)
    end = time.time() + a.duration
    size = int(a.size_mb * 1e6)
    while time.time() < end:
        t0 = time.time()
        try:
            s = connect_retry(a.dst, a.port, end)
            send_bytes(s, size)
            s.close()
            log(f"checkpoint {a.size_mb} MB in {time.time()-t0:.2f}s")
        except (OSError, TimeoutError) as e:
            log("checkpoint error", e)
        gap = a.period * rng.uniform(0.9, 1.1)
        sleep_until(min(end, t0 + gap))


# ---------------------------------------------------------------- video
def mode_video(a):
    """Frame-based UDP stream. Average bitrate = a.mbps; I-frames are
    `iratio` times larger than P-frames and occur every `gop` seconds."""
    rng = random.Random(a.seed)
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4 << 20)
    fps, gop_frames = a.fps, int(a.gop * a.fps)
    bytes_per_gop = a.mbps * 1e6 / 8 * a.gop
    p_size = bytes_per_gop / (gop_frames - 1 + a.iratio)
    mtu = 1400
    pkt = bytes(mtu)
    end = time.time() + a.duration
    nxt, f = time.time(), 0
    while nxt < end:
        size = p_size * (a.iratio if f % gop_frames == 0 else 1.0)
        size = int(size * rng.uniform(0.8, 1.2))
        while size > 0:
            k = min(mtu, size)
            s.sendto(pkt[:k], (a.dst, a.port))
            size -= k
        f += 1
        nxt += 1.0 / fps
        sleep_until(nxt)
    log(f"video sent {f} frames")


# ---------------------------------------------------------------- voip
def mode_voip(a):
    """Each call: 50 packets/s of 172 B (G.711, 20 ms ptime). Runs on both
    endpoints, each sending to the other. Calls are phase-shifted randomly."""
    rng = random.Random(a.seed)
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("0.0.0.0", a.port))
    s.settimeout(0.5)
    end = time.time() + a.duration
    stop = threading.Event()

    def rx():
        while not stop.is_set():
            try:
                s.recv(2048)
            except socket.timeout:
                pass
            except OSError:
                break
    threading.Thread(target=rx, daemon=True).start()

    payload = bytes(172 - 28)  # 172 B on the wire incl. IP+UDP header
    period = 0.020
    offsets = sorted(rng.uniform(0, period) for _ in range(a.calls))
    base, n = time.time(), 0
    while True:
        tick = base + n * period
        if tick > end:
            break
        for off in offsets:
            sleep_until(tick + off)
            s.sendto(payload, (a.dst, a.port))
        n += 1
    stop.set()
    log(f"voip sent {n*a.calls} packets ({a.calls} calls)")


# ---------------------------------------------------------------- logs
def mode_logs(a):
    rng = random.Random(a.seed)
    end = time.time() + a.duration
    s = connect_retry(a.dst, a.port, end, nodelay=True)
    n = 0
    t = time.time()
    while t < end:
        t += rng.expovariate(a.rate)
        sleep_until(t)
        line = (f"{time.time():.6f} host=victim svc=api level=INFO msg="
                + "x" * rng.randint(60, 260) + "\n").encode()
        try:
            s.sendall(line)
        except OSError:
            break
        n += 1
    s.close()
    log(f"logs sent {n} lines")


# ---------------------------------------------------------------- all-reduce
def mode_allreduce(a):
    peers = a.peers.split(",")
    N, r = len(peers), a.rank
    end = time.time() + a.duration
    ls = listener(a.port, peers[r])
    nxt_sock = [None]

    def do_connect():
        nxt_sock[0] = connect_retry(peers[(r + 1) % N], a.port, end)
    th = threading.Thread(target=do_connect)
    th.start()
    ls.settimeout(max(1, a.duration))
    prev, _ = ls.accept()
    th.join()
    nxt = nxt_sock[0]
    for so in (prev, nxt):
        so.settimeout(30)
    chunk = int(a.model_mb * 1e6 / N)
    rounds = 0
    try:
        while time.time() < end:
            time.sleep(a.compute)                 # forward/backward pass
            for _step in range(2 * (N - 1)):       # reduce-scatter + all-gather
                t = threading.Thread(target=safe(send_bytes), args=(nxt, chunk))
                t.start()
                recv_exact(prev, chunk)
                t.join()
            rounds += 1
    except (OSError, ConnectionError) as e:
        log("allreduce stop:", e)
    log(f"allreduce rank {r}: {rounds} rounds")
    for so in (prev, nxt, ls):
        so.close()


# ---------------------------------------------------------------- parameter server
def mode_ps_server(a):
    end = time.time() + a.duration
    ls = listener(a.port)
    ls.settimeout(max(1, a.duration))
    conns = []
    while len(conns) < a.nworkers:
        c, _ = ls.accept()
        c.settimeout(30)
        conns.append(c)
    upd, mdl = int(a.update_mb * 1e6), int(a.model_mb * 1e6)
    rounds = 0
    try:
        while time.time() < end:
            ths = [threading.Thread(target=safe(recv_exact), args=(c, upd)) for c in conns]
            [t.start() for t in ths]
            [t.join() for t in ths]                # barrier: all updates in
            time.sleep(0.05)                       # aggregate
            ths = [threading.Thread(target=safe(send_bytes), args=(c, mdl)) for c in conns]
            [t.start() for t in ths]
            [t.join() for t in ths]
            rounds += 1
    except (OSError, ConnectionError) as e:
        log("ps-server stop:", e)
    log(f"ps-server: {rounds} rounds")


def mode_ps_worker(a):
    end = time.time() + a.duration
    s = connect_retry(a.dst, a.port, end)
    s.settimeout(30)
    upd, mdl = int(a.update_mb * 1e6), int(a.model_mb * 1e6)
    rounds = 0
    try:
        while time.time() < end:
            time.sleep(a.compute)
            send_bytes(s, upd)
            recv_exact(s, mdl)
            rounds += 1
    except (OSError, ConnectionError) as e:
        log("ps-worker stop:", e)
    log(f"ps-worker: {rounds} rounds")


# ---------------------------------------------------------------- shuffle
def mode_shuffle(a):
    """Every node runs this. Compute phase (no traffic), then each node sends
    `part_mb` to every other node in parallel. Phases are aligned to wall-clock
    multiples of `period` so nodes shuffle at the same time (NTP keeps FABRIC
    VMs within a few ms)."""
    peers = [p for p in a.peers.split(",") if p != a.me]
    end = time.time() + a.duration
    ls = listener(a.port, a.me)

    def drain_conn(c):
        buf = bytearray(CHUNK)
        try:
            while c.recv_into(buf):
                pass
        except OSError:
            pass

    def acceptor():
        ls.settimeout(1.0)
        while time.time() < end + 5:
            try:
                c, _ = ls.accept()
            except socket.timeout:
                continue
            threading.Thread(target=drain_conn, args=(c,), daemon=True).start()
    threading.Thread(target=acceptor, daemon=True).start()
    time.sleep(1.0)
    socks = {p: connect_retry(p, a.port, end) for p in peers}
    part = int(a.part_mb * 1e6)
    phases = 0
    while True:
        t0 = (time.time() // a.period + 1) * a.period   # next aligned phase start
        if t0 + a.compute > end:
            break
        sleep_until(t0 + a.compute)
        ths = [threading.Thread(target=safe(send_bytes), args=(socks[p], part)) for p in peers]
        [t.start() for t in ths]
        [t.join() for t in ths]
        phases += 1
    for s in socks.values():
        s.close()
    log(f"shuffle {a.me}: {phases} phases")


# ---------------------------------------------------------------- web clients
def mode_http(a):
    """Open-loop web clients: Poisson request arrivals (a.rate req/s in total)
    spread over a.conns keep-alive connections to an nginx server. Object ids
    follow a Zipf-like popularity so a few objects are requested often."""
    import http.client
    end = time.time() + a.duration
    nobj = a.nobjects
    weights = [1.0 / (i + 1) ** 0.8 for i in range(nobj)]
    done = [0]
    lock = threading.Lock()

    def client(i):
        rng = random.Random((a.seed or 0) * 1000 + i)
        conn = http.client.HTTPConnection(a.dst, 80, timeout=10)
        t = time.time()
        while True:
            t += rng.expovariate(a.rate / a.conns)
            if t > end:
                break
            sleep_until(t)
            obj = rng.choices(range(nobj), weights)[0]
            try:
                conn.request("GET", f"/f/{obj}.bin")
                conn.getresponse().read()
                with lock:
                    done[0] += 1
            except (OSError, http.client.HTTPException):
                conn.close()
                conn = http.client.HTTPConnection(a.dst, 80, timeout=10)
    ths = [threading.Thread(target=client, args=(i,)) for i in range(a.conns)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    log(f"http: {done[0]} requests")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode")
    ap.add_argument("--duration", type=float, default=60)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--dst")
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--size-mb", type=float, default=200)
    ap.add_argument("--period", type=float, default=8)
    ap.add_argument("--mbps", type=float, default=8)
    ap.add_argument("--fps", type=float, default=30)
    ap.add_argument("--gop", type=float, default=2)
    ap.add_argument("--iratio", type=float, default=6)
    ap.add_argument("--calls", type=int, default=20)
    ap.add_argument("--rate", type=float, default=300, help="log lines per second")
    ap.add_argument("--peers")
    ap.add_argument("--me")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--model-mb", type=float, default=40)
    ap.add_argument("--update-mb", type=float, default=20)
    ap.add_argument("--part-mb", type=float, default=30)
    ap.add_argument("--compute", type=float, default=0.5)
    ap.add_argument("--nworkers", type=int, default=2)
    ap.add_argument("--conns", type=int, default=16)
    ap.add_argument("--nobjects", type=int, default=200)
    a = ap.parse_args()
    fn = {"sink": mode_sink, "udpsink": mode_udpsink, "checkpoint": mode_checkpoint,
          "video": mode_video, "voip": mode_voip, "logs": mode_logs,
          "allreduce": mode_allreduce, "ps-server": mode_ps_server,
          "ps-worker": mode_ps_worker, "shuffle": mode_shuffle, "http": mode_http}[a.mode]
    fn(a)


if __name__ == "__main__":
    main()
