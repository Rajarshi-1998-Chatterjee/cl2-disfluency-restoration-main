import os, sys, json, gzip, nbformat
os.environ.update(HF_HUB_OFFLINE="1", HF_TOKEN="unused")
import huggingface_hub
O = "/private/tmp/claude-501/s/080665865693/scratchpad"
huggingface_hub.snapshot_download = lambda *a, **k: f"{O}/pause_model"
nb = nbformat.read("notebooks/mech_interp_restorer_q3c_timing.ipynb", 4)
src = [c.source for c in nb.cells if c.cell_type == "code"]
text = "\n".join(src)
text = text[:text.index("SCORES = {v: run(v) for v in VARIANTS}") + len("SCORES = {v: run(v) for v in VARIANTS}")]
text = text.replace('VARIANTS = ["text", "duration", "pause"]', 'VARIANTS = ["pause"]').replace("%pip", "#")
text = "\n".join(l for l in text.splitlines() if not l.startswith("%"))
text = text.replace('"interp/restorer_eval_test.jsonl.gz"]', '"interp/restorer_eval_test.jsonl.gz"]')
text += "\nSCORED_ = None\n"
# the decoding cell is needed too (FOLLOW, GOLD, ... , pos_score, inserted)
dec = [s for s in src if "def decode_unit" in s][0]
exec(compile(text, "nb1", "exec"), globals())
exec(compile(dec, "nb2", "exec"), globals())
import numpy as np, pandas as pd
cats = json.load(gzip.open(f"{O}/gapcats.json.gz", "rt"))
GC = [g for w in cats for g in w]
assert len(GC) == G
import numpy as np, pandas as pd
cats = json.load(gzip.open(f"{O}/gapcats.json.gz", "rt")); GC = [g for w in cats for g in w]; assert len(GC) == G
removed = np.array([g["removed"] > 0 for g in GC]); noise = np.array([g["noise"] > 0 for g in GC])
gp = np.array([GC[i]["gap"] if GC[i]["gap"] is not None else np.nan for i in range(G)])
X = EXTRA["pause"]; has_gap = X[:, 8] > 0; m = SCORED & NONFINAL
REM = m & INSIDE & has_gap & removed & ~noise; SIL = m & INSIDE & has_gap & ~removed & ~noise
R = lambda mask: np.where(mask)[0]
rng = np.random.default_rng(0); base = SCORES["pause"]
rate = lambda Sx, mask: float(inserted("pause", Sx)[mask].mean())
tg = REM | SIL; edges = np.quantile(gp[tg], np.linspace(0, 1, 11)); edges[-1] += 1
bins = np.clip(np.searchsorted(edges, gp, side="right") - 1, 0, 9)
pd.set_option("display.width", 220, "display.max_columns", 30)
# ---------------- 1. patching the BERT vectors between categories, length-matched, pause inputs kept
def patch(tgt_mask, src_mask, which):
    Pn, Nn = PREV.copy(), NEXT.copy()
    for b in range(10):
        t_, s_ = R(tgt_mask & (bins == b)), R(src_mask & (bins == b))
        if len(t_) == 0 or len(s_) == 0: continue
        pick = rng.choice(s_, len(t_))
        if which in ("before", "both"): Pn[t_] = PREV[pick]
        if which in ("after", "both"): Nn[t_] = NEXT[pick]
    return run("pause", PREV if which == "after" else Pn, NEXT if which == "before" else Nn)
rows = []
for name, tgt, src in [("removed-word gaps <- vectors of a length-matched silence gap", REM, SIL), ("silence gaps <- vectors of a length-matched removed-word gap", SIL, REM)]:
    r = {"patch": name, "n": int(tgt.sum()), "before": rate(base, tgt)}
    for which in ["before", "after", "both"]:
        r[f"vector {which} replaced"] = float(np.mean([rate(patch(tgt, src, which), tgt) for _ in range(3)]))
    rows.append(r)
pt = pd.DataFrame(rows); print(pt.round(3).to_string()); pt.to_csv(f"{O}/probe_patch_vectors.csv", index=False)
# vectors replaced by the mean over all gaps
Sm = run("pause", np.broadcast_to(PREV.astype(np.float32).mean(0, keepdims=True), PREV.shape), np.broadcast_to(NEXT.astype(np.float32).mean(0, keepdims=True), NEXT.shape))
print("both vectors -> mean: removed", round(rate(base, REM), 3), "->", round(rate(Sm, REM), 3), "| silence", round(rate(base, SIL), 3), "->", round(rate(Sm, SIL), 3))

# ---------------- 2. probes: removed vs silence among inside time-gap gaps
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
idx = R(tg); y = removed[idx].astype(int); grp = WID[idx]
nextw = [FOLLOW[g][0] if FOLLOW[g] else "<end>" for g in idx]
prevw = []
for g in idx:
    d = DATA[WID[g]]; i = GI[g]; prevw.append(d["plain"][i - 1] if i > 0 else (d["before"][0] if d["before"] else "<start>"))
loglen = np.log(gp[idx] + 0.01)[:, None]
lenf = np.hstack([loglen, loglen ** 2, np.eye(10)[bins[idx]]])
def onehot(words, top=1500):
    from collections import Counter
    vocab = {w: i for i, (w, _) in enumerate(Counter(words).most_common(top))}
    M = np.zeros((len(words), len(vocab) + 1), dtype=np.float32)
    for r, w in enumerate(words): M[r, vocab.get(w, len(vocab))] = 1
    return M
FEATS = {"gap length only": lenf, "length + next word": np.hstack([lenf, onehot(nextw)]), "length + previous word": np.hstack([lenf, onehot(prevw)]),
         "length + both words": np.hstack([lenf, onehot(nextw), onehot(prevw)]),
         "length + BERT vector after": np.hstack([lenf, NEXT[idx].astype(np.float32)]), "length + BERT vector before": np.hstack([lenf, PREV[idx].astype(np.float32)]),
         "length + both BERT vectors": np.hstack([lenf, PREV[idx].astype(np.float32), NEXT[idx].astype(np.float32)])}
def cv_auc(F, y, grp, C=0.05):
    pred = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(F, y, grp):
        sc = StandardScaler().fit(F[tr]); clf = LogisticRegression(C=C, max_iter=400).fit(sc.transform(F[tr]), y[tr]); pred[te] = clf.decision_function(sc.transform(F[te]))
    within = [roc_auc_score(y[bins[idx] == b], pred[bins[idx] == b]) for b in range(10) if 0 < y[bins[idx] == b].sum() < (bins[idx] == b).sum()]
    return float(roc_auc_score(y, pred)), float(np.mean(within))
rows = []
for name, F in FEATS.items():
    a, w = cv_auc(F, y, grp); rows.append({"features": name, "AUC (5-fold, by window)": a, "mean AUC within length bins": w}); print(rows[-1], flush=True)
yshuf = rng.permutation(y); a, w = cv_auc(FEATS["length + both BERT vectors"], yshuf, grp); rows.append({"features": "both BERT vectors, shuffled labels", "AUC (5-fold, by window)": a, "mean AUC within length bins": w})
pr = pd.DataFrame(rows); print(pr.round(3).to_string()); pr.to_csv(f"{O}/probe_auc.csv", index=False)
print("pause model score on the same gaps: AUC", round(float(roc_auc_score(y, pos_score(base)[idx])), 3), "| within bins", round(float(np.mean([roc_auc_score(y[bins[idx] == b], pos_score(base)[idx][bins[idx] == b]) for b in range(10)])), 3))

# ---------------- 3. which words: share of removed-word gaps among time-gap gaps, by next and previous word
for name, ws in [("next word", nextw), ("previous word", prevw)]:
    df = pd.DataFrame({"w": ws, "removed": y, "model": inserted("pause", base)[idx]})
    g_ = df.groupby("w").agg(n=("removed", "size"), share_removed=("removed", "mean"), model_inserts=("model", "mean")); g_ = g_[g_.n >= 80].sort_values("share_removed")
    print(f"\n{name}: lowest and highest share of removed-word gaps (n>=80)"); print(pd.concat([g_.head(8), g_.tail(8)]).round(3).to_string()); g_.to_csv(f"{O}/probe_words_{name.split()[0]}.csv")
