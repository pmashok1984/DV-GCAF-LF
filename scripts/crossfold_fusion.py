"""
Reproduce the weighted late-fusion results of the paper (Tables 7-10, Figures 3-4)
from the per-fold class probabilities saved by src/fusion.py.

For each test fold k, the neural weight alpha is chosen on the OTHER four folds
(grid 0, 0.05, ..., 1; criterion: mean macro-F1 with all posts visible), then applied to fold k:
    P = alpha * P_neural + (1 - alpha) * P_SVM,   prediction = argmax P
The same alpha is used for every early-detection cut-off K.

Usage:
    unzip results/probs.zip -d results/          # creates results/probs/*.npz
    python scripts/crossfold_fusion.py --probs results/probs --out results/tables
"""
import argparse, os
import numpy as np
import pandas as pd
from scipy.stats import binomtest

DS = ["Twitter16", "Twitter15"]
VARIANTS = ["rvnn", "bigcn", "full", "concat_fusion", "no_gate", "graph_only", "seq_only"]
KEYS = ["all", "5", "10", "20", "40"]
GRID = np.round(np.arange(0, 1.0001, 0.05), 2)
CLASSES = ["NR", "FR", "TR", "UR"]


def macro_f1(y, p):
    f = []
    for c in sorted(set(y)):
        tp = ((p == c) & (y == c)).sum(); fp = ((p == c) & (y != c)).sum(); fn = ((p != c) & (y == c)).sum()
        f.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return float(np.mean(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", default="results/probs")
    ap.add_argument("--out", default="results/tables")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    P = {(ds, v, k): np.load(f"{a.probs}/{ds}_{v}_fold{k}.npz") for ds in DS for v in VARIANTS for k in range(5)}

    rows, preds = [], {}
    for ds in DS:
        for v in VARIANTS:
            for k in range(5):
                score = [np.mean([macro_f1(P[(ds, v, j)]["y"], (al * P[(ds, v, j)]["nn_all"] + (1 - al) * P[(ds, v, j)]["svm_all"]).argmax(1))
                                  for j in range(5) if j != k]) for al in GRID]
                al = GRID[int(np.argmax(score))]
                z = P[(ds, v, k)]; y = z["y"]; r = dict(dataset=ds, variant=v, fold=k, alpha=al)
                for key in KEYS:
                    pf = (al * z["nn_" + key] + (1 - al) * z["svm_" + key]).argmax(1)
                    preds[(ds, v, k, key)] = pf
                    r[f"fus_acc_{key}"] = (pf == y).mean(); r[f"fus_f1_{key}"] = macro_f1(y, pf)
                    r[f"nn_acc_{key}"] = (z["nn_" + key].argmax(1) == y).mean()
                    r[f"svm_acc_{key}"] = (z["svm_" + key].argmax(1) == y).mean()
                pf = preds[(ds, v, k, "all")]
                for c, nm in enumerate(CLASSES):
                    tp = ((pf == c) & (y == c)).sum(); fp = ((pf == c) & (y != c)).sum(); fn = ((pf != c) & (y == c)).sum()
                    r["f1_" + nm] = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
                rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(f"{a.out}/fusion_per_fold.csv", index=False)
    g = df.groupby(["dataset", "variant"], sort=False)
    summary = (g.mean(numeric_only=True).drop(columns="fold") * 100).round(2)
    summary["alpha"] = g.alpha.mean().round(3)
    summary = summary.join((g[["fus_acc_all", "fus_f1_all", "nn_acc_all"]].std() * 100).round(2).add_suffix("_sd"))
    summary.to_csv(f"{a.out}/fusion_crossfold_alpha.csv")
    print(summary[["alpha", "fus_acc_all", "fus_acc_all_sd", "fus_f1_all", "nn_acc_all", "svm_acc_all",
                   "fus_acc_5", "fus_acc_10", "fus_acc_20", "fus_acc_40"]].to_string())

    # exact McNemar tests on the pooled predictions of the five test folds
    def pooled(ds, v, src="fus"):
        return np.concatenate([preds[(ds, v, k, "all")] if src == "fus" else P[(ds, v, k)][src + "_all"].argmax(1) for k in range(5)])
    tests = []
    for ds in DS:
        y = np.concatenate([P[(ds, "full", k)]["y"] for k in range(5)])
        def mc(name, a_, b_):
            ca, cb = a_ == y, b_ == y; n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
            tests.append((ds, name, n01, n10, round(binomtest(n01, n01 + n10, 0.5).pvalue, 4)))
        svm = pooled(ds, "full", "svm")
        for v in ["full", "graph_only", "bigcn", "rvnn"]:
            mc(f"{v}+SVM vs SVM", pooled(ds, v), svm)
        for v in ["bigcn", "rvnn", "graph_only"]:
            mc(f"full+SVM vs {v}+SVM", pooled(ds, "full"), pooled(ds, v))
        for v in ["bigcn", "rvnn"]:
            mc(f"graph_only+SVM vs {v}+SVM", pooled(ds, "graph_only"), pooled(ds, v))
        mc("full+SVM vs full alone", pooled(ds, "full"), pooled(ds, "full", "nn"))
    T = pd.DataFrame(tests, columns=["dataset", "comparison", "only_first_right", "only_second_right", "p_mcnemar"])
    T.to_csv(f"{a.out}/mcnemar_tests.csv", index=False)
    print("\n" + T.to_string())


if __name__ == "__main__":
    main()
