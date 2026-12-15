#!/usr/bin/env python3
"""
Enhancement experiments (all use run-disjoint train/test splits).

  obstime   accuracy vs. observation window length
      python3 analysis/experiments.py obstime --tag base --wins 1,2,3,5,10,20,30
  rate      accuracy vs. probe rate (thins the recorded probes)
      python3 analysis/experiments.py rate --tag base --rates 500,200,100,50,20,10
  transfer  train on one dataset, test on others (intensity / background / topology shift)
      python3 analysis/experiments.py transfer --train base --test int_low,int_high,mixed
  defense   inference accuracy under each defense (+ measured throughput/latency cost)
      python3 analysis/experiments.py defense --tags base,def_vshape,def_vpad,def_tenant
  workcost  work each workload completed per run under each defense (from the workload logs)
      python3 analysis/experiments.py workcost --tags base,def_vshape,def_vpad,def_tenant
  similar   accuracy restricted to each group of deliberately similar workloads
      python3 analysis/experiments.py similar --tag base
  matrix    train-on-X / test-on-Y accuracy for every pair of datasets (+ pooled training sets)
      python3 analysis/experiments.py matrix --tags base,int_low,int_high,mixed,def_vshape,def_vpad,def_tenant
             --pools base+int_low+int_high,base+int_low+int_high+mixed [--equal-runs 8]
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import accuracy_score, classification_report, f1_score  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from analysis.dataset import build, xy  # noqa: E402
from analysis.train_eval import cv_predict, make_models, plot_confusion, run_vote  # noqa: E402
from workloads.catalog import SIMILAR_GROUPS  # noqa: E402
from orchestrate.victim_defense import defense_name  # noqa: E402


def outdir(name):
    d = os.path.join(HERE, "results", "experiments", name)
    os.makedirs(d, exist_ok=True)
    return d


def line_plot(x, ys, xlabel, path, title, logx=False):
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for lab, y in ys.items():
        ax.plot(x, y, marker="o", label=lab)
    ax.set_xlabel(xlabel); ax.set_ylabel("accuracy"); ax.set_ylim(0, 1.02)
    if logx:
        ax.set_xscale("log")
    ax.grid(alpha=0.3); ax.legend(fontsize=8); ax.set_title(title, fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def exp_obstime(a):
    rows = []
    for w in [float(v) for v in a.wins.split(",")]:
        df = build(a.tag, w, max(w, 1.0))   # non-overlapping windows
        X, y, g, _ = xy(df)
        p, _ = cv_predict(make_models()[a.model], X, y, g)
        rt, rp = run_vote(g, y, p)
        rows.append(dict(win_s=w, windows=len(y), win_acc=accuracy_score(y, p),
                         win_f1=f1_score(y, p, average="macro"), run_acc=accuracy_score(rt, rp)))
        print(rows[-1])
    r = pd.DataFrame(rows)
    d = outdir("obstime")
    r.to_csv(os.path.join(d, f"{a.tag}_obstime.csv"), index=False)
    line_plot(r.win_s, {"single window": r.win_acc, "vote over a full run": r.run_acc},
              "observation window (s)", os.path.join(d, f"{a.tag}_obstime.png"),
              f"Accuracy vs observation time ({a.model})", logx=True)


def exp_rate(a):
    rows = []
    for rate in [float(v) for v in a.rates.split(",")]:
        df = build(a.tag, a.win, a.win / 2, rate=rate)
        X, y, g, _ = xy(df)
        p, _ = cv_predict(make_models()[a.model], X, y, g)
        rows.append(dict(rate_pps=rate, probe_kbps=rate * (64 + 28) * 8 / 1000,
                         win_acc=accuracy_score(y, p), win_f1=f1_score(y, p, average="macro")))
        print(rows[-1])
    r = pd.DataFrame(rows)
    d = outdir("rate")
    r.to_csv(os.path.join(d, f"{a.tag}_rate.csv"), index=False)
    line_plot(r.rate_pps, {"window accuracy": r.win_acc}, "probe rate (packets/s)",
              os.path.join(d, f"{a.tag}_rate.png"), f"Accuracy vs probe rate ({a.win:g}s windows)",
              logx=True)


def exp_transfer(a):
    tr_df = pd.concat([build(t, a.win, a.win / 2) for t in a.train.split(",")])
    Xtr, ytr, _, feats = xy(tr_df)
    m = make_models()[a.model].fit(Xtr, ytr)
    d = outdir("transfer")
    rows = []
    for t in a.test.split(","):
        te = build(t, a.win, a.win / 2)
        te = te[te.label.isin(set(ytr))]
        Xte, yte, gte, f2 = xy(te.reindex(columns=list(tr_df.columns)))
        p = m.predict(Xte)
        rt, rp = run_vote(gte, yte, p)
        rows.append(dict(train=a.train, test=t, win_acc=accuracy_score(yte, p),
                         win_f1=f1_score(yte, p, average="macro"), run_acc=accuracy_score(rt, rp)))
        print(rows[-1])
        labels = sorted(set(ytr))
        plot_confusion(yte, p, labels, os.path.join(d, f"confusion_{a.train}_to_{t}.png"),
                       f"train {a.train} -> test {t}  acc={rows[-1]['win_acc']:.3f}")
        with open(os.path.join(d, f"report_{a.train}_to_{t}.txt"), "w") as f:
            f.write(classification_report(yte, p, labels=labels, digits=3, zero_division=0))
    pd.DataFrame(rows).to_csv(os.path.join(d, f"transfer_{a.train}.csv"), index=False)


def exp_defense(a):
    rows = []
    for t in a.tags.split(","):
        df = build(t, a.win, a.win / 2)
        X, y, g, _ = xy(df)
        p, _ = cv_predict(make_models()[a.model], X, y, g)
        rows.append(dict(dataset=t, defense=defense_name(df.trunk_mode.iloc[0],
                                                          df.victim_defense.iloc[0]),
                         win_acc=accuracy_score(y, p), win_f1=f1_score(y, p, average="macro"),
                         chance=1 / len(set(y))))
        print(rows[-1])
    r = pd.DataFrame(rows)
    d = outdir("defense")
    cost_path = os.path.join(HERE, "results", "defense_cost.csv")
    if os.path.exists(cost_path):
        r = r.merge(pd.read_csv(cost_path), on="defense", how="left")
    r.to_csv(os.path.join(d, "defense.csv"), index=False)
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.bar(r.defense, r.win_acc, color="#3b6ea8")
    ax.axhline(r.chance.iloc[0], ls="--", c="gray", label="chance")
    ax.set_ylabel("inference accuracy"); ax.set_ylim(0, 1); ax.legend()
    ax.set_title("Workload inference accuracy under each defense", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(d, "defense.png"), dpi=150); plt.close(fig)


# How much work a workload got done in one run, parsed from its own output.
WORK = {  # label: (node whose log to read, regex, unit, how to combine matches)
    "bulk_transfer": ("victim", r"([\d.]+) Mbits/sec.*receiver", "Mbit/s", "last"),
    "periodic_checkpoint": ("victim", r"checkpoint [\d.]+ MB", "checkpoints", "count"),
    "video_streaming": ("victim", r"udpsink:9002 received ([\d.]+) MB", "MB received", "last"),
    "web_serving": ("victim", r"http: (\d+) requests", "requests", "last"),
    "database_queries": ("victim", r"tps = ([\d.]+)", "transactions/s", "first"),
    "ml_allreduce": ("victim", r"allreduce rank 0: (\d+) rounds", "rounds", "last"),
    "parameter_server": ("victim", r"ps-worker: (\d+) rounds", "rounds", "last"),
    "mapreduce_shuffle": ("victim", r"shuffle [\d.]+: (\d+) phases", "phases", "last"),
    "log_aggregation": ("worker1", r"sink:9006 received ([\d.]+) MB", "MB collected", "last"),
    "storage_replication": ("victim", r"replicate: (\d+) rounds", "replication rounds", "last"),
}


def parse_work(text, regex, how):
    import re
    m = re.findall(regex, text)
    if how == "count":
        return float(len(m))
    if not m:
        return np.nan
    return float(m[0] if how == "first" else m[-1])


def exp_workcost(a):
    rows = []
    for t in a.tags.split(","):
        root = os.path.join(HERE, "data", t)
        meta = pd.read_csv(os.path.join(root, "metadata.csv"), dtype=str).fillna("")
        for _, m in meta.iterrows():
            if m["label"] not in WORK:
                continue
            node, rx, unit, how = WORK[m["label"]]
            p = os.path.join(root, "logs", f"{m['run_id']}__{node}.log")
            if not os.path.exists(p):
                continue
            rows.append(dict(dataset=t, defense=defense_name(m["trunk_mode"], m.get("victim_defense", "")),
                             label=m["label"], unit=unit,
                             work=parse_work(open(p).read(), rx, how)))
    if not rows:
        print("no workload logs found"); return
    w = pd.DataFrame(rows)
    piv = w.groupby(["label", "unit", "defense"])["work"].mean().unstack("defense")
    if "none" in piv.columns:
        rel = piv.div(piv["none"], axis=0).add_suffix(" (x none)")
        piv = pd.concat([piv.round(2), rel.round(2)], axis=1)
    d = outdir("workcost")
    piv.to_csv(os.path.join(d, "workcost.csv"))
    print(piv.to_string())


def _subsample_runs(df, n, seed=0):
    """Keep at most n runs per label (whole runs, never split)."""
    rng = np.random.default_rng(seed)
    keep = []
    for _, g in df.groupby("label"):
        runs = g.run_id.unique()
        keep += list(rng.choice(runs, size=min(n, len(runs)), replace=False))
    return df[df.run_id.isin(keep)]


def exp_matrix(a):
    """Rows = training data, columns = test data. Training and test runs are
    ALWAYS disjoint:
      * column dataset is one of the row's datasets -> 5-fold cross-validation
        grouped by run over the row's data: each run is predicted only by a fold
        model trained without that run (cv_predict asserts no run is shared);
      * otherwise -> train on all of the row's runs, test on the column
        dataset's runs (different runs by construction)."""
    tags = a.tags.split(",")
    pools = [p for p in a.pools.split(",") if p] if a.pools else []
    data = {t: build(t, a.win, a.win / 2) for t in tags}
    cols = list(data[tags[0]].columns)
    acc = pd.DataFrame(index=tags + pools, columns=tags, dtype=float)
    f1 = acc.copy()
    for tr in tags + pools:
        parts = tr.split("+")
        missing = [p for p in parts if p not in data]
        if missing:
            print(f"skip {tr}: {missing} not in --tags")
            continue
        dtr = pd.concat([data[p] for p in parts])
        if a.equal_runs:
            dtr = _subsample_runs(dtr, a.equal_runs)
        X, y, g, _ = xy(dtr.reindex(columns=cols))
        p_cv, _ = cv_predict(make_models()[a.model], X, y, g)     # for in-training test sets
        m = make_models()[a.model].fit(X, y)                       # for unseen test sets
        for te in tags:
            if te in parts:
                sel = np.array([rid.startswith(te + "/") for rid in g])
                yt, pt = y[sel], p_cv[sel]
            else:
                dte = data[te][data[te].label.isin(set(y))]
                Xte, yt, _, _ = xy(dte.reindex(columns=cols))
                pt = m.predict(Xte)
            acc.loc[tr, te] = accuracy_score(yt, pt)
            f1.loc[tr, te] = f1_score(yt, pt, average="macro")
        print(f"train {tr:40s} " + "  ".join(f"{t}={acc.loc[tr, t]:.2f}" for t in tags), flush=True)
    d = outdir("matrix")
    sfx = f"_eq{a.equal_runs}" if a.equal_runs else ""
    acc.to_csv(os.path.join(d, f"matrix_acc{sfx}.csv"))
    f1.to_csv(os.path.join(d, f"matrix_f1{sfx}.csv"))
    fig, ax = plt.subplots(figsize=(1.3 * len(tags) + 2.5, 0.6 * len(acc) + 1.6))
    im = ax.imshow(acc.to_numpy(dtype=float), cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(tags)), tags, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(acc)), [r.replace("+", " + ") for r in acc.index], fontsize=8)
    for i, r in enumerate(acc.index):
        for j, c in enumerate(tags):
            v = acc.loc[r, c]
            if np.isfinite(v):
                cv = c in r.split("+")
                ax.text(j, i, f"{v:.2f}" + ("*" if cv else ""), ha="center", va="center", fontsize=8,
                        color="white" if v > 0.6 else "black", fontweight="bold" if cv else "normal")
    ax.set_xlabel("test set")
    ax.set_ylabel("training set")
    ax.set_title(f"Accuracy, train on row / test on column ({a.model}, {a.win:g}s windows"
                 + (f", {a.equal_runs} runs/class" if a.equal_runs else "") + ")\n"
                 "* = same dataset, scored on held-out runs (5-fold CV grouped by run); "
                 "train and test runs never overlap", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(os.path.join(d, f"matrix{sfx}.png"), dpi=150)
    plt.close(fig)
    print(f"[matrix] wrote {d}/matrix{sfx}.png")


def exp_similar(a):
    df = build(a.tag, a.win, a.win / 2)
    rows = []
    for grp, members in SIMILAR_GROUPS.items():
        sub = df[df.label.isin(members)]
        if sub.label.nunique() < 2:
            continue
        X, y, g, _ = xy(sub)
        p, _ = cv_predict(make_models()[a.model], X, y, g)
        rows.append(dict(group=grp, members=" / ".join(members), win_acc=accuracy_score(y, p),
                         chance=1 / len(members)))
        print(rows[-1])
    pd.DataFrame(rows).to_csv(os.path.join(outdir("similar"), f"{a.tag}_similar.csv"), index=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("exp", choices=["obstime", "rate", "transfer", "defense", "similar", "workcost",
                                    "matrix"])
    ap.add_argument("--tag", default="base")
    ap.add_argument("--tags", default="base")
    ap.add_argument("--train", default="base")
    ap.add_argument("--test", default="int_low,int_high")
    ap.add_argument("--wins", default="1,2,3,5,10,20,30")
    ap.add_argument("--rates", default="500,200,100,50,20,10")
    ap.add_argument("--win", type=float, default=10.0)
    ap.add_argument("--model", default="rf")
    ap.add_argument("--pools", default="", help="pooled training sets, e.g. base+int_low+int_high")
    ap.add_argument("--equal-runs", type=int, default=0,
                    help="cap every training set at N runs per class (fair comparison)")
    a = ap.parse_args(argv)
    globals()[f"exp_{a.exp}"](a)


if __name__ == "__main__":
    main()