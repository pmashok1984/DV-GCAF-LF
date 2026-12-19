"""
Classical machine-learning baselines on TF-IDF features, same 5 folds as DV-GCAF:
  LR, SVM (linear / polynomial deg 3 / RBF / sigmoid), Naive Bayes, KNN (k = 5, 10, 15), Random Forest.
--mode root : source post only;  --mode all : all posts of the cascade.

Usage: python baseline_classic.py --data_dir Rumor_RvNN --dataset Twitter16 --mode root
"""
import argparse, json, time
import numpy as np
from scipy.sparse import lil_matrix
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC, LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
import dvgcaf as D

MODELS = {
    "LR": lambda: LogisticRegression(C=5, max_iter=3000),
    "SVM-linear": lambda: LinearSVC(C=1.0),
    "SVM-poly3": lambda: SVC(kernel="poly", degree=3, C=10),
    "SVM-rbf": lambda: SVC(kernel="rbf", C=10),
    "SVM-sigmoid": lambda: SVC(kernel="sigmoid", C=1),
    "NB": lambda: MultinomialNB(alpha=0.05),
    "KNN-5": lambda: KNeighborsClassifier(5, metric="cosine"),
    "KNN-10": lambda: KNeighborsClassifier(10, metric="cosine"),
    "KNN-15": lambda: KNeighborsClassifier(15, metric="cosine"),
    "RF": lambda: RandomForestClassifier(500, n_jobs=-1, random_state=0),
}

ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", default="Rumor_RvNN")
ap.add_argument("--dataset", default="Twitter16")
ap.add_argument("--mode", default="root", choices=["root", "all"])
ap.add_argument("--models", default=",".join(MODELS))
ap.add_argument("--out", default="results.jsonl")
a = ap.parse_args()
t = D.load_trees(a.data_dir); lab = D.load_labels(a.data_dir, a.dataset)


def X(ids):
    M = lil_matrix((len(ids), D.VOCAB))
    for i, r in enumerate(ids):
        for (p, w, c) in t[r].values():
            if a.mode == "root" and p is not None:
                continue
            for j, x in zip(w, c):
                M[i, j] += x
    return M.tocsr()


folds = []
for k in range(5):
    tr, te = D.load_fold(a.data_dir, a.dataset, k)
    Xtr_raw, Xte_raw = X(tr), X(te)
    tf = TfidfTransformer().fit(Xtr_raw)
    folds.append((tf.transform(Xtr_raw), tf.transform(Xte_raw), Xtr_raw, Xte_raw,
                  [lab[r] for r in tr], [lab[r] for r in te]))

for name in a.models.split(","):
    res, t0 = [], time.time()
    for Xtr, Xte, Ctr, Cte, ytr, yte in folds:
        m = MODELS[name]()
        if name == "NB":                                    # NB works on term counts
            m.fit(Ctr, ytr); p = m.predict(Cte)
        else:
            m.fit(Xtr, ytr); p = m.predict(Xte)
        res.append(D.metrics(yte, p.tolist()))
    avg = {k: float(np.mean([r[k] for r in res])) for k in res[0]}
    avg.update(dataset=a.dataset, variant=f"{name} (TF-IDF, {a.mode})", secs=round(time.time() - t0, 1))
    print(json.dumps(avg), flush=True)
    open(a.out, "a").write(json.dumps(avg) + "\n")
