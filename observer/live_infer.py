#!/usr/bin/env python3
"""
Real-time workload inference, running ONLY on observer1.

It probes continuously, and every --every seconds classifies the last --win
seconds of measurements. The queueing baseline is a sliding minimum over the
last --baseline seconds, which also tracks slow clock drift.

Model: either a model.joblib exported by train_eval.py --export (needs the same
scikit-learn version), or --train-from features.npz to fit a random forest
locally on the observer in a few seconds (robust to version mismatches).

    python3 live_infer.py --dst 10.2.3.2 --train-from features.npz --win 10 --every 2
"""
import argparse
import collections
import os
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "analysis"))
from features import window_features  # noqa: E402
from probe import Prober  # noqa: E402


def load_model(a):
    if a.train_from:
        from sklearn.ensemble import RandomForestClassifier
        d = np.load(a.train_from, allow_pickle=True)
        m = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=0,
                                   class_weight="balanced").fit(d["X"], d["y"])
        return m, list(d["feats"]), float(d["win"])
    import joblib
    b = joblib.load(a.model)
    return b["model"], b["feats"], b["win"]


def count_sent_since(sent, t_ns):
    """Probes are numbered 0..N-1 in send order: binary-search the first one sent
    after t_ns (dict lookups only, safe while the sender thread appends)."""
    hi = len(sent) - 1
    if hi < 0:
        return 0
    lo = 0
    while lo < hi:
        mid = (lo + hi) // 2
        if sent.get(mid, 0) < t_ns:
            lo = mid + 1
        else:
            hi = mid
    return len(sent) - lo


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--port", type=int, default=7000)
    ap.add_argument("--rate", type=float, default=500)
    ap.add_argument("--model", default="model.joblib")
    ap.add_argument("--train-from", default=None)
    ap.add_argument("--win", type=float, default=None, help="default: training window")
    ap.add_argument("--every", type=float, default=2.0)
    ap.add_argument("--baseline", type=float, default=60.0)
    ap.add_argument("--smooth", type=int, default=3, help="majority vote over last K predictions")
    ap.add_argument("--duration", type=float, default=0, help="0 = run until Ctrl-C")
    ap.add_argument("--log", default="live_predictions.csv")
    a = ap.parse_args()

    model, feats, train_win = load_model(a)
    win = a.win or train_win
    print(f"[live] model ready ({len(model.classes_)} classes), window={win}s", flush=True)

    buf = collections.deque()
    lock = threading.Lock()
    T0 = time.time_ns()

    def on_sample(seq, ts, tr, tv):
        with lock:
            buf.append(((ts - T0) / 1e9, (tv - ts) / 1e6, (tr - ts) / 1e6, (tv - tr) / 1e6))

    p = Prober(a.dst, a.port, a.rate, 64, on_sample=on_sample)
    th = threading.Thread(target=p.run, args=(a.duration,), daemon=True)
    th.start()
    recent = collections.deque(maxlen=a.smooth)
    logf = open(a.log, "w")
    logf.write("time,raw_pred,smoothed_pred,confidence\n")
    try:
        time.sleep(win + 0.5)
        while th.is_alive():
            now = (time.time_ns() - T0) / 1e9
            with lock:
                while buf and buf[0][0] < now - max(a.baseline, win):
                    buf.popleft()
                arr = np.array(buf)
            if len(arr) > 50:
                base = np.nanmin(arr[:, 1:], axis=0)
                m = arr[:, 0] >= now - win
                w = {"t": arr[m, 0], "rtt": np.maximum(arr[m, 1] - base[0], 0),
                     "fwd": np.maximum(arr[m, 2] - base[1], 0),
                     "rev": np.maximum(arr[m, 3] - base[2], 0)}
                n_sent = count_sent_since(p.sent, T0 + int((now - win) * 1e9))
                n_lost = max(int(n_sent) - int(m.sum()), 0)
                w["lost"] = np.zeros(len(w["t"]), bool)
                f = window_features(w)
                f["loss_rate"] = n_lost / max(n_sent, 1)
                x = np.nan_to_num(np.array([[f.get(k, 0.0) for k in feats]]))
                prob = model.predict_proba(x)[0]
                raw = model.classes_[int(np.argmax(prob))]
                recent.append(raw)
                sm = collections.Counter(recent).most_common(1)[0][0]
                ts = time.strftime("%H:%M:%S")
                print(f"{ts}  predicted: {sm:22s} (raw {raw}, p={prob.max():.2f})", flush=True)
                logf.write(f"{time.time():.1f},{raw},{sm},{prob.max():.3f}\n"); logf.flush()
            time.sleep(a.every)
    except KeyboardInterrupt:
        p.stop_evt.set()
    logf.close()


if __name__ == "__main__":
    main()
