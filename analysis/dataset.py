"""Build a window-level feature table from a collected dataset folder."""
import hashlib
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from analysis.features import load_trace, to_queueing, window_features, windows  # noqa: E402

META_COLS = ["label", "run_id", "intensity", "background", "trunk_mode", "victim_defense",
             "win_start"]


def subsample(tr, keep_frac, seed):
    if keep_frac >= 1.0:
        return tr
    rng = np.random.default_rng(seed)
    m = rng.random(len(tr["t"])) < keep_frac
    return {k: v[m] for k, v in tr.items()}


def build(tag, win_s=10.0, step_s=5.0, rate=None, max_windows=None, cache=True,
          data_root=None):
    """Returns DataFrame: one row per window, feature columns + META_COLS.
    rate: emulate a lower probe rate (pps) by thinning the recorded probes."""
    root = os.path.join(data_root or os.path.join(HERE, "data"), tag)
    meta = pd.read_csv(os.path.join(root, "metadata.csv"), dtype={"background": str}).fillna("")
    key = hashlib.md5(f"{tag}|{win_s}|{step_s}|{rate}|{max_windows}|{len(meta)}".encode()).hexdigest()[:10]
    cpath = os.path.join(root, f".features_{key}.pkl")
    if cache and os.path.exists(cpath):
        return pd.read_pickle(cpath)
    rows = []
    for _, m in meta.iterrows():
        path = os.path.join(root, m["file"])
        if not os.path.exists(path) and os.path.exists(path + ".gz"):
            path += ".gz"                      # traces may be gzip-compressed to save space
        if not os.path.exists(path):
            continue
        tr = load_trace(path)
        if rate:
            tr = subsample(tr, rate / float(m["probe_rate"]), int(m["rep"]) + 7)
        q = to_queueing(tr)
        for i, (w, s) in enumerate(windows(q, win_s, step_s)):
            if max_windows and i >= max_windows:
                break
            f = window_features(w)
            f.update(label=m["label"], run_id=f"{tag}/{m['run_id']}", intensity=m["intensity"],
                     background=m["background"], trunk_mode=m["trunk_mode"],
                     victim_defense=m.get("victim_defense", "none") or "none", win_start=s)
            rows.append(f)
    df = pd.DataFrame(rows)
    if cache:
        df.to_pickle(cpath)
    return df


def xy(df):
    feats = [c for c in df.columns if c not in META_COLS]
    X = df[feats].to_numpy(dtype=float)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, df["label"].to_numpy(), df["run_id"].to_numpy(), feats
