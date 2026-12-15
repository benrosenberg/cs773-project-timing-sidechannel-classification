#!/usr/bin/env python3
"""
Train and evaluate workload classifiers on a collected dataset.

Training and test windows ALWAYS come from different runs: we use
StratifiedGroupKFold with the run id as the group, so no run contributes
windows to both sides of a split.

    python3 analysis/train_eval.py --tag base                 # compare all models
    python3 analysis/train_eval.py --tag base --models rf --win 5
    python3 analysis/train_eval.py --tag base --export         # features.npz + model for live use

Outputs in results/<tag>/:
  model_comparison.csv          accuracy / macro-F1 (window- and run-level) per model
  report_<model>.txt            per-class precision / recall / F1
  confusion_<model>.png/.csv    row-normalised confusion matrix
  feature_importance.png        top features (random forest)
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,  # noqa: E402
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,  # noqa: E402
                             f1_score)
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from analysis.dataset import build, xy  # noqa: E402


def make_models(seed=0):
    return {
        "rf": RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=seed,
                                     class_weight="balanced"),
        "extratrees": ExtraTreesClassifier(n_estimators=400, n_jobs=-1, random_state=seed,
                                           class_weight="balanced"),
        "hgb": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08,
                                              random_state=seed),
        "svm": make_pipeline(StandardScaler(), SVC(C=10, gamma="scale")),
        "knn": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7)),
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0)),
        "mlp": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64),
                                                             max_iter=800, random_state=seed)),
    }


def run_vote(groups, y_true, y_pred):
    """Run-level prediction = majority vote over that run's windows."""
    df = pd.DataFrame({"g": groups, "t": y_true, "p": y_pred})
    agg = df.groupby("g").agg(t=("t", "first"), p=("p", lambda s: s.value_counts().index[0]))
    return agg["t"].to_numpy(), agg["p"].to_numpy()


def cv_predict(model, X, y, groups, folds=5, seed=0):
    n_runs_min = pd.Series(groups).groupby(y).nunique().min()
    k = int(max(2, min(folds, n_runs_min)))
    cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    pred = np.empty(len(y), dtype=object)
    for tr, te in cv.split(X, y, groups):
        assert not set(groups[tr]) & set(groups[te]), "run leakage between train and test"
        m = clone(model)
        m.fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    return pred.astype(str), k


def plot_confusion(y, p, labels, path, title):
    cm = confusion_matrix(y, p, labels=labels)
    cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(path.replace(".png", ".csv"))
    fig, ax = plt.subplots(figsize=(1.0 + 0.62 * len(labels), 0.8 + 0.55 * len(labels)))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=55, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j]:
                ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_importance(model, feats, path, top=25):
    imp = model.feature_importances_
    o = np.argsort(imp)[::-1][:top]
    fig, ax = plt.subplots(figsize=(6, 0.25 * top + 1))
    ax.barh(range(top)[::-1], imp[o], color="#3b6ea8")
    ax.set_yticks(range(top)[::-1], [feats[i] for i in o], fontsize=7)
    ax.set_xlabel("mean decrease in impurity"); ax.set_title("Top features (random forest)")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="base")
    ap.add_argument("--win", type=float, default=10.0, help="window length (s)")
    ap.add_argument("--step", type=float, default=5.0, help="window step (s)")
    ap.add_argument("--models", default="rf,extratrees,hgb,svm,knn,logreg,mlp")
    ap.add_argument("--exclude", default="", help="comma list of labels to drop")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--export", action="store_true",
                    help="write features.npz + rf model.joblib for live_infer.py")
    a = ap.parse_args(argv)

    df = build(a.tag, a.win, a.step)
    if a.exclude:
        df = df[~df["label"].isin(a.exclude.split(","))]
    X, y, g, feats = xy(df)
    labels = sorted(set(y))
    out = os.path.join(HERE, "results", a.tag)
    os.makedirs(out, exist_ok=True)
    print(f"[train] {len(y)} windows, {len(set(g))} runs, {len(labels)} classes, "
          f"{len(feats)} features (win={a.win}s)")

    rows = []
    for name in a.models.split(","):
        model = make_models()[name]
        p, k = cv_predict(model, X, y, g, a.folds)
        rt, rp = run_vote(g, y, p)
        r = dict(model=name, folds=k, win_acc=accuracy_score(y, p),
                 win_macro_f1=f1_score(y, p, average="macro"),
                 run_acc=accuracy_score(rt, rp), run_macro_f1=f1_score(rt, rp, average="macro"))
        rows.append(r)
        print(f"  {name:10s} window acc={r['win_acc']:.3f} F1={r['win_macro_f1']:.3f} | "
              f"run-vote acc={r['run_acc']:.3f}")
        rep = classification_report(y, p, labels=labels, digits=3, zero_division=0)
        with open(os.path.join(out, f"report_{name}.txt"), "w") as f:
            f.write(f"# {name}, {k}-fold StratifiedGroupKFold by run, window={a.win}s\n")
            f.write(f"# window accuracy {r['win_acc']:.4f}, run-vote accuracy {r['run_acc']:.4f}\n\n")
            f.write(rep)
            f.write("\n\n# run-level (majority vote)\n")
            f.write(classification_report(rt, rp, labels=labels, digits=3, zero_division=0))
        plot_confusion(y, p, labels, os.path.join(out, f"confusion_{name}.png"),
                       f"{a.tag}: {name}, window={a.win:g}s, acc={r['win_acc']:.3f}")
    pd.DataFrame(rows).to_csv(os.path.join(out, "model_comparison.csv"), index=False)

    rf = make_models()["rf"].fit(X, y)
    plot_importance(rf, feats, os.path.join(out, "feature_importance.png"))
    with open(os.path.join(out, "run_info.json"), "w") as f:
        json.dump(dict(tag=a.tag, win=a.win, step=a.step, n_windows=len(y),
                       n_runs=len(set(g)), classes=labels), f, indent=1)
    if a.export:
        np.savez_compressed(os.path.join(out, "features.npz"), X=X, y=y, feats=np.array(feats),
                            win=a.win)
        import joblib
        joblib.dump({"model": rf, "feats": feats, "win": a.win}, os.path.join(out, "model.joblib"))
        print(f"[train] exported features.npz + model.joblib to {out}")
    print(f"[train] results in {out}")


if __name__ == "__main__":
    main()
