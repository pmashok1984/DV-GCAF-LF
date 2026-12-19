"""
Hyper-parameter search with five optimisers under the SAME evaluation budget (agents x (iters + 1)):
  random  - random search (Bergstra & Bengio, 2012)
  grid    - grid search: evenly spaced subset of a full grid, same budget
  woa     - Whale Optimization Algorithm (Mirjalili & Lewis, 2016)
  hwgwo   - hybrid whale / grey-wolf (GWO three-leader encircling + WOA spiral and search-for-prey)
  wmvo    - hybrid Whale & Multi-Verse optimiser, Table 1 of Paper 2 (proposed in our earlier work)
Fitness = mean macro-F1 over 3 stratified inner validation splits of the TRAINING fold
(inner cross-validation; the test fold is never used). --cv sets the number of splits.
Works for any model: --variant full (DV-GCAF), bigcn, rvnn, or an ablation.

Writes <out>.json (best settings + convergence curve) and <out>_only.json (settings for dvgcaf.py --hp),
and appends a summary line to results_optim.jsonl.

Usage:
  python search.py --data_dir Rumor_RvNN --dataset Twitter16 --variant full --optimizer wmvo --out hp_t16_full_wmvo
"""
import argparse, itertools, json, math, random, time
import numpy as np
import dvgcaf as D

SPACE = [  # name, kind, values / (low, high)
    ("d", "cat", [64, 128, 192]),
    ("heads", "cat", [2, 4, 8]),
    ("gat_layers", "cat", [1, 2, 3]),
    ("drop", "lin", (0.1, 0.5)),
    ("lr", "log", (3e-4, 3e-3)),
    ("wd", "log", (1e-6, 1e-3)),
    ("max_nodes", "cat", [32, 64, 128]),
]
DIM = len(SPACE)
# The search keeps its OWN random generator: run_fold() reseeds numpy's global generator for
# every training, which would otherwise make every "random" draw of the search repeat itself.
RNG = np.random.default_rng(0)
KEYS = ("d", "heads", "gat_layers", "drop", "lr", "wd", "max_nodes")


def decode(x):
    hp = dict(D.DEFAULT_HP)
    for xi, (name, kind, v) in zip(x, SPACE):
        xi = float(np.clip(xi, 0, 1))
        if kind == "cat":
            hp[name] = v[min(int(xi * len(v)), len(v) - 1)]
        elif kind == "lin":
            hp[name] = v[0] + xi * (v[1] - v[0])
        else:
            hp[name] = math.exp(math.log(v[0]) + xi * (math.log(v[1]) - math.log(v[0])))
    return hp


# ------------------------------------------------------------------ population updates (maximisation)
def woa_step(X, fit, i, a, best, b=1.0):
    x = X[i]; r1, r2 = RNG.random(DIM), RNG.random(DIM)
    A, C = 2 * a * r1 - a, 2 * r2
    if RNG.random() < 0.5:
        ref = best if np.all(np.abs(A) < 1) else X[RNG.integers(len(X))]   # encircle vs search for prey
        return np.clip(ref - A * np.abs(C * ref - x), 0, 1)
    l = RNG.uniform(-1, 1)                                                # bubble-net spiral
    return np.clip(np.abs(best - x) * math.exp(b * l) * math.cos(2 * math.pi * l) + best, 0, 1)


def hwgwo_step(X, fit, i, a, best, b=1.0):
    x = X[i]
    order = np.argsort(-fit); leaders = [X[order[0]], X[order[1]], X[order[min(2, len(X) - 1)]]]
    r1, r2 = RNG.random(DIM), RNG.random(DIM); A, C = 2 * a * r1 - a, 2 * r2
    if RNG.random() < 0.5:
        if np.all(np.abs(A) < 1):                                               # GWO three-leader encircling
            out = np.zeros(DIM)
            for L in leaders:
                A_ = 2 * a * RNG.random(DIM) - a; C_ = 2 * RNG.random(DIM)
                out += L - A_ * np.abs(C_ * L - x)
            return np.clip(out / 3, 0, 1)
        rnd = X[RNG.integers(len(X))]
        return np.clip(rnd - A * np.abs(C * rnd - x), 0, 1)
    l = RNG.uniform(-1, 1)
    return np.clip(np.abs(leaders[0] - x) * math.exp(b * l) * math.cos(2 * math.pi * l) + leaders[0], 0, 1)


def wmvo_step(X, fit, i, a, best):
    """Paper 2, Table 1: X_i(t+1) = X_ref + rand*(X_i - X_ref) + a*d*U(-1,1), d = ||X_i - X_ref||."""
    x = X[i]
    j = RNG.choice([k for k in range(len(X)) if k != i])
    ref = X[j] if fit[j] > fit[i] else RNG.random(DIM)
    d = np.linalg.norm(x - ref)
    return np.clip(ref + RNG.random() * (x - ref) + a * d * RNG.uniform(-1, 1, DIM), 0, 1)


STEPS = {"woa": woa_step, "hwgwo": hwgwo_step, "wmvo": wmvo_step}


def grid_points(budget):
    levels = [np.linspace(0, 1, len(v), endpoint=False) + 0.5 / len(v) if k == "cat" else np.array([0.25, 0.75])
              for _, k, v in SPACE]
    full = list(itertools.product(*levels))
    idx = np.linspace(0, len(full) - 1, budget).round().astype(int)            # evenly spaced subset
    return [np.array(full[i]) for i in idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="Rumor_RvNN")
    ap.add_argument("--dataset", default="Twitter16")
    ap.add_argument("--variant", default="full")
    ap.add_argument("--optimizer", default="wmvo", choices=["random", "grid", "woa", "hwgwo", "wmvo"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--agents", type=int, default=8)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--search_epochs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cv", type=int, default=3, help="inner validation splits per fitness evaluation")
    ap.add_argument("--out", default="best_hp")
    a = ap.parse_args()
    global RNG
    RNG = np.random.default_rng(a.seed)
    random.seed(a.seed)
    trees, labels = D.load_trees(a.data_dir), D.load_labels(a.data_dir, a.dataset)
    train, _ = D.load_fold(a.data_dir, a.dataset, a.fold)
    train = [r for r in train if r in trees and r in labels]
    rng = random.Random(a.seed); train = list(train); rng.shuffle(train)
    # Inner cross-validation on the TRAINING fold only, stratified by class:
    # each candidate setting is scored by its mean macro-F1 over a.cv validation splits.
    by_class = {}
    for r in train:
        by_class.setdefault(labels[r], []).append(r)
    parts = [[] for _ in range(a.cv)]
    for c in sorted(by_class):
        for i, r in enumerate(by_class[c]):
            parts[i % a.cv].append(r)
    splits = [([r for j, p in enumerate(parts) if j != k for r in p], parts[k]) for k in range(a.cv)]

    curve, t0 = [], time.time()
    state = dict(best_f=-1.0, best_x=None)

    def fitness(x):
        hp = decode(x); hp["epochs"] = a.search_epochs
        f = float(np.mean([D.run_fold(trees, labels, tr_ids, va_ids, hp, a.variant, seed=1 + k)["macro_f1"]
                           for k, (tr_ids, va_ids) in enumerate(splits)]))
        if f > state["best_f"]:
            state["best_f"], state["best_x"] = f, np.array(x).copy()
        curve.append(dict(evaluation=len(curve) + 1, best_val_f1=state["best_f"], secs=round(time.time() - t0, 1)))
        print(json.dumps(curve[-1]), flush=True)
        return f

    budget = a.agents * (a.iters + 1)
    if a.optimizer == "random":
        for _ in range(budget):
            fitness(RNG.random(DIM))
    elif a.optimizer == "grid":
        for x in grid_points(budget):
            fitness(x)
    else:
        step = STEPS[a.optimizer]
        X = RNG.random((a.agents, DIM))
        fit = np.array([fitness(x) for x in X])
        for t in range(a.iters):
            av = 2 - t * (2 / a.iters)                                           # a: 2 -> 0
            for i in range(a.agents):
                cand = step(X, fit, i, av, state["best_x"])
                f = fitness(cand)
                if a.optimizer == "wmvo" or f > fit[i]:                         # W-MVO replaces (Paper 2); others greedy
                    X[i], fit[i] = cand, f

    best_hp = decode(state["best_x"])
    only = {k: best_hp[k] for k in KEYS}
    json.dump(dict(optimizer=a.optimizer, variant=a.variant, dataset=a.dataset, best_val_f1=state["best_f"],
                   best_hp=only, minutes=round((time.time() - t0) / 60, 2), curve=curve),
              open(a.out + ".json", "w"), indent=2)
    json.dump(only, open(a.out + "_only.json", "w"), indent=2)
    summary = dict(dataset=a.dataset, variant=a.variant, optimizer=a.optimizer, evaluations=budget, cv=a.cv,
                   best_val_f1=state["best_f"], minutes=round((time.time() - t0) / 60, 2), hp=only)
    print("SUMMARY", json.dumps(summary), flush=True)
    open("results_optim.jsonl", "a").write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
