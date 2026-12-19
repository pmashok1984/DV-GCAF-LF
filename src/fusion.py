"""
Late fusion of a propagation model with a lexical TF-IDF SVM (the late-fusion idea of Paper 1).

For every fold:  P_fused = alpha * P_neural + (1 - alpha) * P_SVM,  prediction = argmax P_fused.
alpha is fixed to 0.5 in advance (equal weights); it is NOT tuned on the test folds.
The SVM (RBF, C = 10, Platt-scaled probabilities) is trained on TF-IDF of all posts of the training cascades;
for early detection it sees only the first K posts of each test cascade, like the neural model.
Every neural model gets the same SVM partner, so RvNN+SVM and BiGCN+SVM are fair comparisons for DV-GCAF+SVM.
Per-fold probabilities are saved in probs/ (for significance tests and an alpha-sensitivity figure).

Usage: python fusion.py --data_dir Rumor_RvNN --dataset Twitter16 --variants rvnn,bigcn,full --early_list 5,10,20,40
"""
import argparse, json, os, time
import numpy as np
from scipy.sparse import lil_matrix
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.svm import SVC
import dvgcaf as D

ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", default="Rumor_RvNN")
ap.add_argument("--dataset", default="Twitter16", choices=["Twitter15", "Twitter16"])
ap.add_argument("--variants", default="rvnn,bigcn,full,concat_fusion,no_gate,graph_only,seq_only")
ap.add_argument("--hp_pattern", default="hp_{ds}_{v}_hwgwo_only.json",
                help="tuned settings per model; the four ablations use the file of 'full'")
ap.add_argument("--early_list", default="5,10,20,40")
ap.add_argument("--alpha", type=float, default=0.5)
ap.add_argument("--folds", default="0,1,2,3,4")
ap.add_argument("--out", default="results_fusion.jsonl")
ap.add_argument("--probs_dir", default="probs")
a = ap.parse_args()
os.makedirs(a.probs_dir, exist_ok=True)
EARLY = [int(x) for x in a.early_list.split(",") if x]
trees, labels = D.load_trees(a.data_dir), D.load_labels(a.data_dir, a.dataset)
ABL = ("concat_fusion", "no_gate", "graph_only", "seq_only")


def first_k(r, K):
    """Node ids of cascade r in arrival order (root first), as in dvgcaf.build_sample."""
    t = trees[r]; idxs = sorted(t)
    root = next((i for i in idxs if t[i][0] is None), idxs[0])
    order = [root] + [i for i in idxs if i != root]
    return order if K is None else order[:K]


def bow(ids, K=None):
    M = lil_matrix((len(ids), D.VOCAB))
    for n, r in enumerate(ids):
        for i in first_k(r, K):
            for j, x in zip(trees[r][i][1], trees[r][i][2]):
                M[n, j] += x
    return M.tocsr()


svm_cache = {}
def svm_probs(k):
    """Fit the SVM once per fold; return test ids, labels and probabilities for all posts and each K."""
    if k in svm_cache:
        return svm_cache[k]
    tr, te = D.load_fold(a.data_dir, a.dataset, k)
    tr = [r for r in tr if r in trees and r in labels]; te = [r for r in te if r in trees and r in labels]
    tf = TfidfTransformer().fit(bow(tr))
    svm = SVC(kernel="rbf", C=10, probability=True, random_state=k).fit(tf.transform(bow(tr)), [labels[r] for r in tr])
    P = {"all": svm.predict_proba(tf.transform(bow(te)))}
    for K in EARLY:
        P[K] = svm.predict_proba(tf.transform(bow(te, K)))
    order = list(svm.classes_)
    P = {key: np.stack([p[:, order.index(c)] if c in order else np.zeros(len(te)) for c in range(4)], 1)
         for key, p in P.items()}
    svm_cache[k] = (te, P)
    return svm_cache[k]


def mean(rows):
    return {key: float(np.mean([r[key] for r in rows])) for key in rows[0] if key not in ("fold", "secs")}


for v in a.variants.split(","):
    hp = dict(D.DEFAULT_HP)
    f = a.hp_pattern.format(ds=a.dataset, v="full" if v in ABL else v)
    if os.path.exists(f):
        hp.update(json.load(open(f)))
    else:
        print(f"WARNING: {f} not found, default settings used for {v}", flush=True)
    rows = []
    for k in [int(x) for x in a.folds.split(",")]:
        t0 = time.time()
        te, Ps = svm_probs(k)
        tr, te_ids = D.load_fold(a.data_dir, a.dataset, k)
        m = D.run_fold(trees, labels, tr, te_ids, hp, v, seed=k, early_list=EARLY, return_probs=True)
        assert m["_ids"] == te, "test order mismatch"
        y = np.array([labels[r] for r in te]); Pn = m["_probs"]
        row = {}
        for key in ["all"] + EARLY:
            fused = a.alpha * Pn[key] + (1 - a.alpha) * Ps[key]
            mf, mn, ms = D.metrics(y, fused.argmax(1)), D.metrics(y, Pn[key].argmax(1)), D.metrics(y, Ps[key].argmax(1))
            if key == "all":
                row.update(mf); row.update(nn_acc=mn["acc"], nn_f1=mn["macro_f1"], svm_acc=ms["acc"], svm_f1=ms["macro_f1"])
            else:
                row.update({f"early{key}_acc": mf["acc"], f"early{key}_f1": mf["macro_f1"],
                            f"early{key}_nn_acc": mn["acc"], f"early{key}_svm_acc": ms["acc"]})
        np.savez(os.path.join(a.probs_dir, f"{a.dataset}_{v}_fold{k}.npz"), y=y,
                 **{f"nn_{key}": Pn[key] for key in Pn}, **{f"svm_{key}": Ps[key] for key in Ps})
        row.update(fold=k, secs=round(time.time() - t0, 1)); rows.append(row)
        print(json.dumps(row), flush=True)
    avg = mean(rows); avg.update(dataset=a.dataset, variant=f"{v}+SVM", alpha=a.alpha, hp=hp)
    print("MEAN", json.dumps(avg), flush=True)
    with open(a.out, "a") as fh:
        fh.write(json.dumps(avg) + "\n")
