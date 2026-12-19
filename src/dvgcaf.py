"""
DV-GCAF: Dual-View Gated Co-Attention Fusion for rumour / fake-news detection on Twitter.

View 1 (temporal):  posts of a cascade in arrival order -> MHA-BiLSTM (continuation of Paper 2).
View 2 (structural): propagation tree -> bidirectional graph attention (top-down + bottom-up),
                     with root-feature enhancement.
Fusion:             cross-view co-attention + learned gate (replaces Paper 1's concatenation late fusion).
Tuning:             W-MVO hyper-parameter search (Paper 2 optimiser), compared with random, grid, WOA, HW-GWO in search.py.

Data: Twitter15 / Twitter16 propagation trees from https://github.com/majingCUHK/Rumor_RvNN
      (resource/data.TD_RvNN.vol_5000.txt, resource/TwitterXX_label_All.txt, nfold/*).

Usage:
  python dvgcaf.py --data_dir Rumor_RvNN --dataset Twitter16 --variant full
  variants: full | seq_only | graph_only | concat_fusion | no_gate   (DV-GCAF and its ablations)
            bigcn (Bian et al., 2020) | rvnn (Ma et al., 2018)  (propagation baselines)
  --early K  : evaluate using only the first K posts of every cascade (early detection)
"""
import argparse, json, os, random, time
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LABELS = {"non-rumor": 0, "false": 1, "true": 2, "unverified": 3}
VOCAB = 5000
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IDF = np.ones(VOCAB, dtype=np.float32)
  # set per fold from training cascades (TF-IDF node features)


# ----------------------------------------------------------------------------- data
def load_trees(data_dir):
    trees = defaultdict(dict)  # root -> idx -> (parent, words, counts)
    with open(os.path.join(data_dir, "resource", "data.TD_RvNN.vol_5000.txt")) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            root, par, cur = p[0], p[1], int(p[2])
            words, counts = [], []
            if len(p) > 5 and p[5].strip():
                for wc in p[5].split():
                    w, c = wc.split(":")
                    words.append(int(w)); counts.append(float(c))
            trees[root][cur] = (None if par == "None" else int(par), words, counts)
    return trees


def load_labels(data_dir, dataset):
    lab = {}
    with open(os.path.join(data_dir, "resource", f"{dataset}_label_All.txt")) as f:
        for line in f:
            p = line.split("\t")
            lab[p[2]] = LABELS[p[0]]
    return lab


def load_fold(data_dir, dataset, k):
    def rd(name):
        with open(os.path.join(data_dir, "nfold", name)) as f:
            return [l.strip() for l in f if l.strip()]
    tag = dataset.replace("Twitter", "")
    return rd(f"RNNtrainSet_Twitter{tag}{k}_tree.txt"), rd(f"RNNtestSet_Twitter{tag}{k}_tree.txt")


def build_sample(tree, max_nodes, root_id=None):
    """Return node list ordered by post index (arrival order), truncated to max_nodes."""
    idxs = sorted(tree.keys())
    # root = node whose parent is None (fallback: smallest index)
    root = next((i for i in idxs if tree[i][0] is None), idxs[0])
    order = [root] + [i for i in idxs if i != root]
    order = order[:max_nodes]
    pos = {i: k for k, i in enumerate(order)}
    n = len(order)
    parent = [-1] * n
    for i in order[1:]:
        par = tree[i][0]
        parent[pos[i]] = pos.get(par, 0) if par is not None else 0  # dangling -> attach to root
    depth = [0] * n
    for k in range(1, n):
        depth[k] = depth[parent[k]] + 1 if parent[k] < k else 1
    children = [0] * n
    for k in range(1, n):
        children[parent[k]] += 1
    words = [tree[i][1] for i in order]
    counts = [tree[i][2] for i in order]
    struct = np.stack([
        np.log1p(np.array(depth, dtype=np.float32)),
        np.log1p(np.array(children, dtype=np.float32)),
        np.log1p(np.arange(n, dtype=np.float32)),
    ], 1)
    return dict(words=words, counts=counts, parent=parent, struct=struct, n=n)


def collate(samples, labels):
    B = len(samples); N = max(s["n"] for s in samples)
    flat_w, flat_c, offsets, node_batch = [], [], [], []
    mask = torch.zeros(B, N, dtype=torch.bool)
    td = torch.zeros(B, N, N)  # td[b, child, parent] = 1 : child receives from parent
    struct = torch.zeros(B, N, 3)
    off = 0
    for b, s in enumerate(samples):
        mask[b, : s["n"]] = True
        struct[b, : s["n"]] = torch.from_numpy(s["struct"])
        for k in range(s["n"]):
            offsets.append(off)
            w = s["words"][k] or [0]; c = s["counts"][k] or [0.0]
            v = [x * IDF[j] for j, x in zip(w, c)]
            nrm = (sum(x * x for x in v) ** 0.5) or 1.0
            flat_w += w; flat_c += [x / nrm for x in v]; off += len(w)
            if k > 0:
                td[b, k, s["parent"][k]] = 1.0
    parent = torch.zeros(B, N, dtype=torch.long)
    for b, s in enumerate(samples):
        parent[b, : s["n"]] = torch.tensor([max(p, 0) for p in s["parent"]])
    return dict(
        parent=parent,
        words=torch.tensor(flat_w), counts=torch.tensor(flat_c, dtype=torch.float32),
        offsets=torch.tensor(offsets), mask=mask, td=td, struct=struct,
        y=torch.tensor(labels), B=B, N=N,
    )


# ----------------------------------------------------------------------------- model
class GraphAttn(nn.Module):
    """Single-head dense graph attention layer over an adjacency (with self loops)."""
    def __init__(self, d_in, d_out, drop):
        super().__init__()
        self.W = nn.Linear(d_in, d_out, bias=False)
        self.a_src = nn.Linear(d_out, 1, bias=False)
        self.a_dst = nn.Linear(d_out, 1, bias=False)
        self.drop = nn.Dropout(drop)

    def forward(self, h, adj, mask):
        z = self.W(h)                                        # B,N,d
        e = self.a_dst(z) + self.a_src(z).transpose(1, 2)    # B,N(dst),N(src)
        e = F.leaky_relu(e, 0.2)
        eye = torch.eye(adj.size(1), device=adj.device).unsqueeze(0)
        allowed = (adj + eye) > 0
        allowed = allowed & mask.unsqueeze(1) & mask.unsqueeze(2)
        e = e.masked_fill(~allowed, -1e9)
        att = self.drop(torch.softmax(e, -1))
        return att @ z


class BiGAT(nn.Module):
    """Top-down and bottom-up graph attention with root-feature enhancement."""
    def __init__(self, d, layers, drop):
        super().__init__()
        self.td = nn.ModuleList([GraphAttn(d if i == 0 else 2 * d, d, drop) for i in range(layers)])
        self.bu = nn.ModuleList([GraphAttn(d if i == 0 else 2 * d, d, drop) for i in range(layers)])
        self.drop = nn.Dropout(drop)

    def run(self, layers, h0, adj, mask):
        h = h0
        root0 = h0[:, :1]
        for i, L in enumerate(layers):
            out = F.elu(L(h, adj, mask))
            out = self.drop(out)
            h = torch.cat([out, root0.expand_as(out)], -1)  # root enhancement
            root0 = out[:, :1]
        return h

    def forward(self, h, td, mask):
        h_td = self.run(self.td, h, td, mask)
        h_bu = self.run(self.bu, h, td.transpose(1, 2), mask)
        return torch.cat([h_td, h_bu], -1)                  # B,N,4d


class DVGCAF(nn.Module):
    def __init__(self, d=128, heads=4, gat_layers=2, drop=0.3, variant="full"):
        super().__init__()
        self.variant = variant
        self.emb = nn.EmbeddingBag(VOCAB, d, mode="sum")
        self.wide = nn.EmbeddingBag(VOCAB, 4, mode="sum")   # wide source-post channel (linear on root TF-IDF)
        self.struct = nn.Linear(3, d)
        self.in_drop = nn.Dropout(drop)
        # temporal view: MHA-BiLSTM
        self.lstm = nn.LSTM(d, d, batch_first=True, bidirectional=True)
        self.mha = nn.MultiheadAttention(2 * d, heads, dropout=drop, batch_first=True)
        self.seq_proj = nn.Linear(2 * d, 2 * d)
        # structural view: Bi-GAT
        self.gat = BiGAT(d, gat_layers, drop)
        self.graph_proj = nn.Linear(4 * d, 2 * d)
        # cross-view co-attention + gate
        self.s2g = nn.MultiheadAttention(2 * d, heads, dropout=drop, batch_first=True)
        self.g2s = nn.MultiheadAttention(2 * d, heads, dropout=drop, batch_first=True)
        self.gate = nn.Linear(4 * d, 2 * d)
        out_in = 4 * d if variant == "concat_fusion" else 2 * d
        self.cls = nn.Sequential(nn.Linear(out_in + d, d), nn.ReLU(), nn.Dropout(drop), nn.Linear(d, 4))

    @staticmethod
    def pool(h, mask):
        m = mask.unsqueeze(-1).float()
        mean = (h * m).sum(1) / m.sum(1).clamp(min=1)
        mx = h.masked_fill(~mask.unsqueeze(-1), -1e9).max(1).values
        return 0.5 * (mean + mx)

    def forward(self, bt):
        B, N, mask = bt["B"], bt["N"], bt["mask"]
        x = self.emb(bt["words"], bt["offsets"], per_sample_weights=bt["counts"])
        xw = self.wide(bt["words"], bt["offsets"], per_sample_weights=bt["counts"])
        hw = xw.new_zeros(B, N, 4); hw[mask] = xw
        h = x.new_zeros(B, N, x.size(-1))
        h[mask] = x
        h = self.in_drop(h + self.struct(bt["struct"]))
        root = h[:, 0]

        lengths = mask.sum(1)
        need_seq = self.variant != "graph_only"
        need_graph = self.variant != "seq_only"
        if need_seq:
            packed = nn.utils.rnn.pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=False)
            s, _ = self.lstm(packed)
            s, _ = nn.utils.rnn.pad_packed_sequence(s, batch_first=True, total_length=N)
            a, _ = self.mha(s, s, s, key_padding_mask=~mask)
            S = self.seq_proj(s + a)                          # B,N,2d
        if need_graph:
            G = self.graph_proj(self.gat(h, bt["td"], mask))  # B,N,2d

        if self.variant == "seq_only":
            z = self.pool(S, mask)
        elif self.variant == "graph_only":
            z = self.pool(G, mask)
        elif self.variant == "concat_fusion":                 # Paper-1 style late fusion
            z = torch.cat([self.pool(S, mask), self.pool(G, mask)], -1)
        else:
            S2, _ = self.s2g(S, G, G, key_padding_mask=~mask)  # temporal queries structure
            G2, _ = self.g2s(G, S, S, key_padding_mask=~mask)  # structure queries temporal
            zs, zg = self.pool(S + S2, mask), self.pool(G + G2, mask)
            if self.variant == "no_gate":
                z = 0.5 * (zs + zg)
            else:
                g = torch.sigmoid(self.gate(torch.cat([zs, zg], -1)))
                z = g * zs + (1 - g) * zg
        return self.cls(torch.cat([z, root], -1)) + hw[:, 0]


# ----------------------------------------------------------------------------- model registry
GRAPH_BASELINES = ("bigcn", "rvnn")


def make_model(variant, hp):
    if variant in GRAPH_BASELINES:
        import baselines_nn as BN
        if variant == "bigcn":
            return BN.BiGCN(hp["d"], hp["drop"])
        return BN.TDRvNN(hp["d"], hp["drop"])
    return DVGCAF(hp["d"], hp["heads"], hp["gat_layers"], hp["drop"], variant)


# ----------------------------------------------------------------------------- train / eval
def metrics(y, p):
    """Accuracy, macro-F1 over the classes present in y, and per-class F1 (Twitter15/16 label names)."""
    y, p = np.array(y), np.array(p)
    acc = float((y == p).mean())
    classes = sorted(set(y.tolist()))
    f1 = [0.0] * 4
    for c in classes:
        tp = ((p == c) & (y == c)).sum(); fp = ((p == c) & (y != c)).sum(); fn = ((p != c) & (y == c)).sum()
        pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
        f1[c] = float(2 * pr * rc / (pr + rc)) if pr + rc else 0.0
    return dict(acc=acc, macro_f1=float(np.mean([f1[c] for c in classes])),
                f1_NR=f1[0], f1_FR=f1[1], f1_TR=f1[2], f1_UR=f1[3])


def batches(ids, cache, labels, bs, shuffle):
    ids = list(ids)
    if shuffle:
        random.shuffle(ids)
    for i in range(0, len(ids), bs):
        chunk = ids[i:i + bs]
        bt = collate([cache[r] for r in chunk], [labels[r] for r in chunk])
        yield {k: (v.to(DEVICE) if torch.is_tensor(v) else v) for k, v in bt.items()}


def run_fold(trees, labels, train_ids, test_ids, hp, variant, early=None, seed=0, verbose=False, early_list=None,
             return_probs=False):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    train_ids = [r for r in train_ids if r in trees and r in labels]
    test_ids = [r for r in test_ids if r in trees and r in labels]
    global IDF
    df = np.zeros(VOCAB); ndoc = 0
    for r in train_ids:
        for (_, w, _) in trees[r].values():
            ndoc += 1
            for j in set(w): df[j] += 1
    IDF = np.log((1 + ndoc) / (1 + df)) + 1.0
    cache_tr = {r: build_sample(trees[r], hp["max_nodes"], r) for r in train_ids}
    cache_te = {r: build_sample(trees[r], early or hp["max_nodes"], r) for r in test_ids}
    model = make_model(variant, hp).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    for ep in range(hp["epochs"]):
        model.train()
        for bt in batches(train_ids, cache_tr, labels, hp["bs"], True):
            opt.zero_grad()
            loss = F.cross_entropy(model(bt), bt["y"])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        if verbose:
            print(f"  epoch {ep+1} loss {loss.item():.3f}", flush=True)
    model.eval()
    probs = {}
    def evaluate(cache, key):
        ys, ps, pr = [], [], []
        with torch.no_grad():
            for bt in batches(test_ids, cache, labels, 64, False):
                lo = model(bt)
                ps += lo.argmax(-1).tolist(); ys += bt["y"].tolist()
                pr.append(torch.softmax(lo, -1).cpu().numpy())
        probs[key] = np.concatenate(pr)
        return metrics(ys, ps)
    out = evaluate(cache_te, "all")
    for K in (early_list or []):  # early detection: same trained model, only the first K posts visible
        m = evaluate({r: build_sample(trees[r], K, r) for r in test_ids}, K)
        out[f"early{K}_acc"], out[f"early{K}_f1"] = m["acc"], m["macro_f1"]
    if return_probs:
        out["_probs"], out["_ids"] = probs, test_ids
    return out


DEFAULT_HP = dict(d=128, heads=4, gat_layers=2, drop=0.4, lr=2e-3, wd=1e-4, epochs=40, bs=32, max_nodes=64)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="Rumor_RvNN")
    ap.add_argument("--dataset", default="Twitter16", choices=["Twitter15", "Twitter16"])
    ap.add_argument("--variant", default="full")
    ap.add_argument("--early", type=int, default=None)
    ap.add_argument("--early_list", default="", help="e.g. 5,10,20,40: also evaluate with only the first K posts")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--hp", default=None, help="json file with tuned hyper-parameters")
    ap.add_argument("--tag", default=None, help="optional label stored as 'optimizer' in the results line")
    ap.add_argument("--out", default="results.jsonl")
    a = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    hp = dict(DEFAULT_HP)
    if a.hp:
        hp.update(json.load(open(a.hp)))
    trees, labels = load_trees(a.data_dir), load_labels(a.data_dir, a.dataset)
    res = []
    for k in [int(x) for x in a.folds.split(",")]:
        tr, te = load_fold(a.data_dir, a.dataset, k)
        t0 = time.time()
        m = run_fold(trees, labels, tr, te, hp, a.variant, a.early, seed=k,
                     early_list=[int(x) for x in a.early_list.split(",") if x])
        m.update(fold=k, secs=round(time.time() - t0, 1)); res.append(m)
        print(json.dumps(m), flush=True)
    avg = {key: float(np.mean([r[key] for r in res])) for key in res[0] if key not in ("fold", "secs")}
    avg.update(dataset=a.dataset, variant=a.variant, early=a.early, hp=hp)
    if a.tag:
        avg["optimizer"] = a.tag
    print("MEAN", json.dumps(avg), flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(avg) + "\n")
