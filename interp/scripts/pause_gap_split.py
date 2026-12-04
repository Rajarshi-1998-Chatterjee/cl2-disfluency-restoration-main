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
print("loaded", G, "gaps")
import numpy as np, pandas as pd
cats = json.load(gzip.open(f"{O}/gapcats.json.gz", "rt"))
GC = [g for w in cats for g in w]
assert len(GC) == G
removed = np.array([g["removed"] > 0 for g in GC]); noise = np.array([g["noise"] > 0 for g in GC])
P = EXTRA["pause"]; has_gap = P[:, 8] > 0                     # time between the two kept words above 20 ms
S = SCORES["pause"]; ins = inserted("pause", S); sc = pos_score(S)
gold_ins = np.array([bool(x) for x in GOLD])
cat = np.where(~has_gap, "no time gap",
      np.where(removed & ~noise, "time gap: removed word(s)",
      np.where(removed & noise, "time gap: removed word(s) and noise",
      np.where(noise, "time gap: noise only", "time gap: silence only"))))
m = SCORED & NONFINAL
rows = []
for c in ["no time gap", "time gap: removed word(s)", "time gap: removed word(s) and noise", "time gap: noise only", "time gap: silence only"]:
    k = m & (cat == c)
    rows.append({"category": c, "gaps": int(k.sum()), "share of all scored gaps": k.sum() / m.sum(),
                 "gold insertion rate": gold_ins[k].mean(), "pause model inserts": ins[k].mean(),
                 "mean score": float(sc[k].mean()), "median pause z": float(np.median(P[k, 7])),
                 "median gap (s)": float(np.median([GC[i]["gap"] for i in np.where(k)[0] if GC[i]["gap"] is not None])) if k.any() else np.nan})
tab = pd.DataFrame(rows); pd.set_option("display.width", 250, "display.max_columns", 20); print(tab.round(3).to_string())
# removed words but the gold has no unit (unscored types or unk)
k = m & has_gap & removed; print("removed-word time-gap gaps with an empty gold:", int((k & ~gold_ins).sum()), "of", int(k.sum()))
print("removed-word gaps with NO time gap:", int((m & ~has_gap & removed).sum()), "gold insertions with no time gap:", int((m & ~has_gap & gold_ins).sum()))
# performance on time-gap gaps only
tg = m & has_gap
from sklearn.metrics import roc_auc_score
def A(y, s, k): 
    y = y[k]; return float(roc_auc_score(y, s[k])) if 0 < y.sum() < len(y) else float("nan")
print("\nAUC inside the time-gap gaps (insertion vs none):")
for name, s in [("pause model score", sc), ("pause z", P[:, 7]), ("duration before z", P[:, 5]), ("duration after z", P[:, 2])]:
    print(f"  {name}: {A(gold_ins, s, tg):.3f}")
print("AUC removed-word gaps vs silence/noise-only gaps, all time-gap gaps:")
for name, s in [("pause model score", sc), ("pause z", P[:, 7])]:
    print(f"  {name}: {A(removed, s, tg):.3f}")
# precision / recall of the pause model by origin
print("\nPause model insert decisions on time-gap gaps: precision", round(float((ins & gold_ins)[tg].sum() / max(ins[tg].sum(), 1)), 3), "recall", round(float((ins & gold_ins)[tg].sum() / gold_ins[tg].sum()), 3))
print("Overall false insertions by category (share of the model's false insertions):")
fp = m & ins & ~gold_ins
print({c: round(float((fp & (cat == c)).sum() / fp.sum()), 3) for c in tab["category"]})
print("model's insertions by category:", {c: int((m & ins & (cat == c)).sum()) for c in tab["category"]})
# gold removals by pause bucket among removed-word gaps
rem_gap = m & has_gap & removed & gold_ins
rt = np.array([GC[i]["removed_time"] for i in range(G)]); gp = np.array([GC[i]["gap"] if GC[i]["gap"] is not None else np.nan for i in range(G)])
print("\nremoved-word gaps: median removed time", float(np.nanmedian(rt[rem_gap])), "median gap", float(np.nanmedian(gp[rem_gap])), "share where gap >= 0.9*removed time", float(np.nanmean(gp[rem_gap] >= 0.9 * rt[rem_gap])))
sil = m & has_gap & (cat == "time gap: silence only")
print("silence-only gaps: median gap", float(np.nanmedian(gp[sil])))
# by gold type of the first unit among removed-word gaps
for t in TYPES:
    k = m & has_gap & (TYPE_A == t); print(f"{t}: gaps with time gap {int(k.sum())} of {int((m & (TYPE_A == t)).sum())}; model inserts {ins[k].mean():.3f}")
tab.to_csv(f"{O}/pause_split_table.csv", index=False)
# per-gap duration of time gap: bins of the gap length for silence vs removed
bins = [0.02, 0.1, 0.25, 0.5, 1.0, 100]
rows = []
for lo, hi in zip(bins[:-1], bins[1:]):
    k = m & has_gap & (gp > lo) & (gp <= hi)
    rows.append({"gap (s)": f"{lo}-{hi}", "gaps": int(k.sum()), "gold insertion rate": gold_ins[k].mean(), "model inserts": ins[k].mean(),
                 "share removed words": removed[k].mean(), "share silence only": (cat[k] == "time gap: silence only").mean()})
bt = pd.DataFrame(rows); print(bt.round(3).to_string()); bt.to_csv(f"{O}/pause_split_by_gaplength.csv", index=False)
sc_all = SCORED
pred = has_gap & sc_all; tp = (pred & gold_ins & sc_all).sum(); P_ = tp / pred.sum(); R_ = tp / (gold_ins & sc_all).sum()
print("RULE 'time gap > 20 ms => insert' (all scored gaps incl. final): P", round(float(P_), 3), "R", round(float(R_), 3), "F1", round(float(2 * P_ * R_ / (P_ + R_)), 3))
mm = metrics("pause", S); print("pause model:", {k: round(v, 3) for k, v in mm.items()})
# within time-gap gaps only, gap-F1 of the model vs the rule (rule: F1 of always-insert)
tgm = sc_all & has_gap
p = (ins & tgm).sum(); t = (gold_ins & tgm).sum(); tpm = (ins & gold_ins & tgm).sum()
print("on time-gap gaps: model P", round(float(tpm / p), 3), "R", round(float(tpm / t), 3), "F1", round(float(2 * tpm / (p + t)), 3), "| always-insert F1", round(float(2 * t / (tgm.sum() + t)), 3))
