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
gold_ins = np.array([bool(x) for x in GOLD])
REM = m & INSIDE & has_gap & removed & ~noise; SIL = m & INSIDE & has_gap & ~removed & ~noise; NOG = m & INSIDE & ~has_gap
print("inside utterances: removed", REM.sum(), "silence", SIL.sum(), "no gap", NOG.sum())
PC = [7, 8, 9]
rng = np.random.default_rng(0)
def rate(Sx, mask): return float(inserted("pause", Sx)[mask].mean())
def with_pause(src, targets):
    Xn = X.copy(); Xn[np.ix_(targets, PC)] = X[np.ix_(src, PC)]; return run("pause", PREV, NEXT, Xn)
base = SCORES["pause"]
R = lambda mask: np.where(mask)[0]
res = []
def trial(name, tgt_mask, src_mask, reps=5):
    t = R(tgt_mask); out = []
    for _ in range(reps):
        s = rng.choice(R(src_mask), len(t)); out.append(rate(with_pause(s, t), tgt_mask))
    res.append({"swap": name, "n": len(t), "before": rate(base, tgt_mask), "after": float(np.mean(out))})
trial("removed <- pause of a random silence gap", REM, SIL)
trial("removed <- no time gap", REM, NOG)
trial("silence <- pause of a random removed gap", SIL, REM)
trial("silence <- no time gap", SIL, NOG)
trial("no time gap <- pause of a random removed gap", NOG, REM, reps=1)
trial("no time gap <- pause of a random silence gap", NOG, SIL, reps=1)
tab = pd.DataFrame(res); pd.set_option("display.width", 200, "display.max_columns", 20); print(tab.round(3).to_string())
tg = REM | SIL; edges = np.quantile(gp[tg], np.linspace(0, 1, 11)); edges[-1] += 1
bins = np.clip(np.searchsorted(edges, gp, side="right") - 1, 0, 9)
swapped = X.copy()
for b in range(10):
    r_, s_ = R(REM & (bins == b)), R(SIL & (bins == b))
    if len(r_) == 0 or len(s_) == 0: continue
    swapped[np.ix_(r_, PC)] = X[np.ix_(rng.choice(s_, len(r_)), PC)]
    swapped[np.ix_(s_, PC)] = X[np.ix_(rng.choice(r_, len(s_)), PC)]
Sm = run("pause", PREV, NEXT, swapped)
rows = []
for b in range(10):
    r_, s_ = (REM & (bins == b)), (SIL & (bins == b))
    rows.append({"length bin": b + 1, "gap range (s)": f"{np.nanmin(gp[tg & (bins == b)]):.2f}-{np.nanmax(gp[tg & (bins == b)]):.2f}", "removed n": int(r_.sum()), "silence n": int(s_.sum()),
                 "removed: model inserts": rate(base, r_), "silence: model inserts": rate(base, s_),
                 "removed after swap": rate(Sm, r_), "silence after swap": rate(Sm, s_), "share removed": float(r_.sum() / (r_.sum() + s_.sum()))})
bt = pd.DataFrame(rows); print(bt.round(3).to_string())
print("length-matched swap, removed:", round(rate(base, REM), 3), "->", round(rate(Sm, REM), 3), "| silence:", round(rate(base, SIL), 3), "->", round(rate(Sm, SIL), 3))
allt = m & INSIDE & has_gap
perm = X.copy(); t = R(allt); perm[np.ix_(t, PC)] = X[np.ix_(rng.permutation(t), PC)]
print("global metrics original:", {k: round(v, 3) for k, v in metrics("pause", base).items()})
print("permuting the pause inputs among all inside time-gap gaps:", {k: round(v, 3) for k, v in metrics("pause", run("pause", PREV, NEXT, perm)).items()})
print("length-matched swap between removed and silence:", {k: round(v, 3) for k, v in metrics("pause", Sm).items()})
tab.to_csv(f"{O}/swap_cross.csv", index=False); bt.to_csv(f"{O}/swap_length_matched.csv", index=False)
