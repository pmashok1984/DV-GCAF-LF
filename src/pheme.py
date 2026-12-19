"""
PHEME loader for DV-GCAF, plus leave-one-event-out (LOEO) evaluation.

Expected layout (extended 9-event PHEME, figshare article 6392078, after extracting the archive):
  <root>/all-rnr-annotated-threads/<event>-all-rnr-threads/{rumours,non-rumours}/<thread_id>/
        source-tweets/<thread_id>.json, reactions/*.json, annotation.json, structure.json

Tasks:
  rnr       : rumour (1) vs non-rumour (0), all threads
  veracity  : among rumours only: false (1), true (2), unverified (3)  (same ids as Twitter15/16)

Each thread becomes the same tree format that dvgcaf.run_fold() uses:
  trees[root_id][post_index] = (parent_index or None, word_ids, counts)
Posts are ordered by creation time; parent = in_reply_to_status_id (falls back to the source).
Vocabulary = 5,000 most frequent tokens of the TRAINING events of each LOEO fold.

Usage:
  python pheme.py --pheme_dir PHEME --task rnr --variant full --out results_pheme.jsonl
  variants as in dvgcaf.py (full, ablations, bigcn, rvnn)
"""
import argparse, glob, json, os, re, time
from collections import Counter, defaultdict
from email.utils import parsedate_to_datetime
import numpy as np
import dvgcaf as D

TOK = re.compile(r"[a-z0-9#@']+")


def tokens(text):
    text = re.sub(r"https?://\S+", " url ", text.lower())
    text = re.sub(r"@\w+", " @user ", text)
    return TOK.findall(text)


def ts(tw):
    try:
        return parsedate_to_datetime(tw["created_at"]).timestamp()
    except Exception:
        return 0.0


def veracity(ann):
    """Kochkina et al. (2018) conversion of PHEME annotation.json to a veracity label."""
    mis = str(ann.get("misinformation", "0")); tru = str(ann.get("true", "0"))
    if mis == "1" and tru == "0":
        return "false"
    if mis == "0" and tru == "1":
        return "true"
    return "unverified"


def read_threads(pheme_dir):
    """Return list of dicts: event, root, label_rnr, label_ver, posts=[(id, parent_id, tokens, time)]."""
    pattern = os.path.join(pheme_dir, "**", "*-all-rnr-threads")
    out = []
    for ev_dir in sorted(glob.glob(pattern, recursive=True)):
        event = os.path.basename(ev_dir).replace("-all-rnr-threads", "")
        for kind in ("rumours", "non-rumours"):
            for th in sorted(glob.glob(os.path.join(ev_dir, kind, "*"))):
                if not os.path.isdir(th):
                    continue
                src_files = glob.glob(os.path.join(th, "source-tweets", "*.json"))
                if not src_files:
                    continue
                src = json.load(open(src_files[0], encoding="utf-8"))
                root = str(src["id_str"] if "id_str" in src else src["id"])
                posts = [(root, None, tokens(src.get("text", "")), ts(src))]
                for rf in glob.glob(os.path.join(th, "reactions", "*.json")):
                    tw = json.load(open(rf, encoding="utf-8"))
                    pid = str(tw.get("id_str", tw.get("id")))
                    if pid == root:
                        continue
                    par = tw.get("in_reply_to_status_id_str") or tw.get("in_reply_to_status_id")
                    posts.append((pid, str(par) if par else root, tokens(tw.get("text", "")), ts(tw)))
                ann_f = os.path.join(th, "annotation.json")
                ver = veracity(json.load(open(ann_f))) if (kind == "rumours" and os.path.exists(ann_f)) else None
                out.append(dict(event=event, root=root, rnr=1 if kind == "rumours" else 0, ver=ver,
                                posts=[posts[0]] + sorted(posts[1:], key=lambda p: p[3])))
    return out


def to_trees(threads, vocab):
    idx = {w: i for i, w in enumerate(vocab)}
    trees = {}
    for t in threads:
        pos = {p[0]: k for k, p in enumerate(t["posts"])}
        tree = {}
        for k, (pid, par, toks, _) in enumerate(t["posts"]):
            c = Counter(idx[w] for w in toks if w in idx)
            parent = None if k == 0 else pos.get(par, 0)
            if parent is not None and parent >= k:   # reply arrived before its parent's timestamp: attach to root
                parent = 0
            tree[k] = (parent, list(c.keys()), [float(v) for v in c.values()])
        trees[t["root"]] = tree
    return trees


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pheme_dir", default="PHEME")
    ap.add_argument("--task", default="rnr", choices=["rnr", "veracity"])
    ap.add_argument("--variant", default="full")
    ap.add_argument("--hp", default=None)
    ap.add_argument("--early_list", default="")
    ap.add_argument("--min_test", type=int, default=20, help="skip events with fewer test threads")
    ap.add_argument("--out", default="results_pheme.jsonl")
    a = ap.parse_args()
    hp = dict(D.DEFAULT_HP)
    if a.hp:
        hp.update(json.load(open(a.hp)))
    threads = read_threads(a.pheme_dir)
    if a.task == "veracity":
        threads = [t for t in threads if t["ver"] is not None]
        lab = {t["root"]: {"false": 1, "true": 2, "unverified": 3}[t["ver"]] for t in threads}
    else:
        lab = {t["root"]: t["rnr"] for t in threads}
    events = sorted(set(t["event"] for t in threads))
    print(f"{len(threads)} threads, events: {Counter(t['event'] for t in threads)}", flush=True)
    res, total = [], 0
    for ev in events:
        tr = [t for t in threads if t["event"] != ev]; te = [t for t in threads if t["event"] == ev]
        if len(te) < a.min_test:
            continue
        vocab = [w for w, _ in Counter(w for t in tr for p in t["posts"] for w in p[2]).most_common(D.VOCAB)]
        trees = to_trees(threads, vocab)
        t0 = time.time()
        m = D.run_fold(trees, lab, [t["root"] for t in tr], [t["root"] for t in te], hp, a.variant, seed=0,
                       early_list=[int(x) for x in a.early_list.split(",") if x])
        m.update(event=ev, n_test=len(te), secs=round(time.time() - t0, 1)); res.append(m); total += len(te)
        print(json.dumps(m), flush=True)
    # macro over events and micro (weighted by test size)
    keys = [k for k in res[0] if k not in ("event", "n_test", "secs")]
    avg = {k: float(np.mean([r[k] for r in res])) for k in keys}
    avg.update({f"weighted_{k}": float(sum(r[k] * r["n_test"] for r in res) / total) for k in ("acc", "macro_f1")})
    avg.update(dataset=f"PHEME-{a.task}", variant=a.variant, protocol="leave-one-event-out", hp=hp)
    print("MEAN", json.dumps(avg), flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(avg) + "\n")


if __name__ == "__main__":
    main()
