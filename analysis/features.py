"""
Turn a probe trace into queueing-delay series and fixed-length feature vectors.

Signals (all in milliseconds, per probe):
  fwd  queueing delay A->B (observer1 -> observer2, same direction as victim -> workers)
  rev  queueing delay B->A
  rtt  round-trip queueing delay
plus probe loss.

Only numpy is required, so this module also runs on the observer node.
"""
import numpy as np

GRID_HZ = 100            # resampling rate for spectral / temporal features
BUSY_MS = 1.0            # a queue is "busy" when queueing delay exceeds this
THRESH_MS = (0.2, 1.0, 5.0, 15.0)
AC_LAGS_S = (0.02, 0.1, 0.5, 1.0, 2.0, 5.0)
BANDS_HZ = ((0.05, 0.3), (0.3, 1.0), (1.0, 3.0), (3.0, 10.0), (10.0, 50.0))


# ---------------------------------------------------------------- loading
def load_trace(path):
    """Returns dict with t (s from start, every sent probe), rtt/fwd/rev in ms
    (NaN where lost) and lost mask."""
    a = np.genfromtxt(path, delimiter=",", skip_header=1, filling_values=np.nan)
    a = np.atleast_2d(a)
    return trace_from_arrays(a[:, 1], a[:, 2], a[:, 3])


def trace_from_arrays(t_send, t_refl, t_recv):
    t_send = np.asarray(t_send, dtype=float)
    t_refl = np.asarray(t_refl, dtype=float)
    t_recv = np.asarray(t_recv, dtype=float)
    t0 = t_send[0] if len(t_send) else 0.0
    t = (t_send - t0) / 1e9
    rtt = (t_recv - t_send) / 1e6
    fwd = (t_refl - t_send) / 1e6
    rev = (t_recv - t_refl) / 1e6
    lost = ~np.isfinite(rtt)
    return {"t": t, "rtt": rtt, "fwd": fwd, "rev": rev, "lost": lost}


def remove_drift(t, x, seg_s=2.0):
    """One-way delays drift slowly because the two clocks run at slightly
    different rates. Fit a line through per-segment minima (the 'empty queue'
    floor) and subtract it."""
    ok = np.isfinite(x)
    if ok.sum() < 10:
        return x
    tt, xx = t[ok], x[ok]
    seg = np.floor(tt / seg_s)
    mins_t, mins_x = [], []
    for s in np.unique(seg):
        m = seg == s
        j = np.argmin(xx[m])
        mins_t.append(tt[m][j]); mins_x.append(xx[m][j])
    if len(mins_t) >= 3:
        slope, icpt = np.polyfit(mins_t, mins_x, 1)
        return x - (slope * t + icpt)
    return x - np.nanmin(x)


def to_queueing(tr, baseline=None, drift=True):
    """Subtract propagation/transmission delay + clock offset. `baseline`
    (dict of minima) lets the live classifier use a running minimum."""
    out = dict(tr)
    for k in ("fwd", "rev"):
        x = tr[k]
        if drift and baseline is None:
            x = remove_drift(tr["t"], x)
        out[k] = x
    for k in ("rtt", "fwd", "rev"):
        base = baseline[k] if baseline else np.nanmin(out[k]) if np.isfinite(out[k]).any() else 0
        out[k] = np.maximum(out[k] - base, 0.0)
    return out


def windows(tr, win_s, step_s, start_s=0.0):
    """Yield sub-traces of length win_s every step_s seconds."""
    t = tr["t"]
    if len(t) == 0:
        return
    tmax = t[-1]
    s = start_s
    while s + win_s <= tmax + 1e-9:
        m = (t >= s) & (t < s + win_s)
        if m.sum() > 5:
            yield {k: v[m] for k, v in tr.items()}, s
        s += step_s


# ---------------------------------------------------------------- features
def _grid(t, x, dur):
    """Bin-average onto a uniform grid, forward-fill empty bins."""
    n = max(int(round(dur * GRID_HZ)), 1)
    ok = np.isfinite(x)
    idx = np.clip(((t[ok] - t[0]) * GRID_HZ).astype(int), 0, n - 1)
    s = np.bincount(idx, weights=x[ok], minlength=n)
    c = np.bincount(idx, minlength=n)
    g = np.full(n, np.nan)
    g[c > 0] = s[c > 0] / c[c > 0]
    # forward fill, then back fill the head
    valid = np.where(np.isfinite(g), np.arange(n), 0)
    np.maximum.accumulate(valid, out=valid)
    g = g[valid]
    if not np.isfinite(g[0]):
        first = np.flatnonzero(np.isfinite(g))
        g[: first[0] if len(first) else n] = g[first[0]] if len(first) else 0.0
    return g


def _autocorr(g, lag):
    if lag <= 0 or lag >= len(g) - 2:
        return 0.0
    a, b = g[:-lag], g[lag:]
    sa, sb = a.std(), b.std()
    if sa < 1e-9 or sb < 1e-9:
        return 0.0
    return float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb))


def _runs(mask):
    """Lengths of consecutive True runs and False runs in a boolean array."""
    if len(mask) == 0:
        return np.array([]), np.array([])
    d = np.diff(np.concatenate(([0], mask.astype(int), [0])))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    on = ends - starts
    gaps = starts[1:] - ends[:-1] if len(starts) > 1 else np.array([])
    return on, gaps


def series_features(t, x, dur, prefix):
    f = {}
    v = x[np.isfinite(x)]
    if len(v) < 5:
        v = np.zeros(5)
    pct = np.percentile(v, [5, 25, 50, 75, 95, 99])
    f.update({f"{prefix}_mean": v.mean(), f"{prefix}_std": v.std(), f"{prefix}_max": v.max(),
              f"{prefix}_p05": pct[0], f"{prefix}_p25": pct[1], f"{prefix}_p50": pct[2],
              f"{prefix}_p75": pct[3], f"{prefix}_p95": pct[4], f"{prefix}_p99": pct[5],
              f"{prefix}_iqr": pct[3] - pct[1]})
    sd = v.std()
    f[f"{prefix}_skew"] = float(np.mean(((v - v.mean()) / sd) ** 3)) if sd > 1e-9 else 0.0
    for th in THRESH_MS:
        f[f"{prefix}_frac_gt{th:g}"] = float(np.mean(v > th))
    dv = np.abs(np.diff(v))
    f[f"{prefix}_jit_mean"] = dv.mean() if len(dv) else 0.0
    f[f"{prefix}_jit_p95"] = np.percentile(dv, 95) if len(dv) else 0.0

    g = _grid(t, x, dur)
    for lag in AC_LAGS_S:
        f[f"{prefix}_ac{lag:g}s"] = _autocorr(g, int(lag * GRID_HZ))
    # spectrum
    gz = g - g.mean()
    P = np.abs(np.fft.rfft(gz * np.hanning(len(gz)))) ** 2
    fr = np.fft.rfftfreq(len(gz), 1 / GRID_HZ)
    tot = P[1:].sum() + 1e-12
    for lo, hi in BANDS_HZ:
        m = (fr >= lo) & (fr < hi)
        f[f"{prefix}_band{lo:g}-{hi:g}"] = float(P[m].sum() / tot)
    m = (fr >= 0.05) & (fr <= 10)
    if m.any() and P[m].sum() > 0:
        k = np.argmax(P[m])
        f[f"{prefix}_domfreq"] = float(fr[m][k])
        f[f"{prefix}_dompow"] = float(P[m][k] / (P[m].sum() + 1e-12))
    else:
        f[f"{prefix}_domfreq"] = 0.0
        f[f"{prefix}_dompow"] = 0.0
    # busy / idle episodes
    on, gaps = _runs(g > BUSY_MS)
    f[f"{prefix}_busy_frac"] = float(np.mean(g > BUSY_MS))
    f[f"{prefix}_busy_rate"] = len(on) / dur
    f[f"{prefix}_busy_mean_s"] = on.mean() / GRID_HZ if len(on) else 0.0
    f[f"{prefix}_busy_max_s"] = on.max() / GRID_HZ if len(on) else 0.0
    f[f"{prefix}_gap_mean_s"] = gaps.mean() / GRID_HZ if len(gaps) else dur
    f[f"{prefix}_gap_cv"] = gaps.std() / gaps.mean() if len(gaps) > 1 and gaps.mean() > 0 else 0.0
    return f, g


def window_features(w):
    t = w["t"]
    dur = max(t[-1] - t[0], 1e-3)
    f = {}
    grids = {}
    for k in ("fwd", "rev", "rtt"):
        fk, grids[k] = series_features(t, w[k], dur, k)
        f.update(fk)
    lost = w["lost"]
    f["loss_rate"] = float(lost.mean())
    on, _ = _runs(lost)
    f["loss_burst_mean"] = on.mean() if len(on) else 0.0
    gf, gr = grids["fwd"], grids["rev"]
    f["fwd_rev_corr"] = (float(np.corrcoef(gf, gr)[0, 1])
                         if gf.std() > 1e-9 and gr.std() > 1e-9 else 0.0)
    f["fwd_rev_ratio"] = float(np.log((gf.mean() + 0.01) / (gr.mean() + 0.01)))
    return f


def trace_features(tr, win_s=10.0, step_s=5.0):
    """Feature dicts for every window of a raw trace (offline use)."""
    q = to_queueing(tr)
    return [(s, window_features(w)) for w, s in windows(q, win_s, step_s)]


def feature_names():
    rng = np.random.default_rng(0)
    n = 2000
    t = np.sort(rng.uniform(0, 10, n))
    w = {"t": t, "rtt": rng.random(n), "fwd": rng.random(n), "rev": rng.random(n),
         "lost": np.zeros(n, bool)}
    return list(window_features(w).keys())
