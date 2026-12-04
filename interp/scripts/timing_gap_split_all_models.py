import os, sys, json, gzip, nbformat
os.environ.update(HF_HUB_OFFLINE="1", HF_TOKEN="unused")
import huggingface_hub
O = "/private/tmp/claude-501/s/080665865693/scratchpad"
huggingface_hub.snapshot_download = lambda *a, **k: f"{O}/pause_model"
nb = nbformat.read("notebooks/mech_interp_restorer_q3c_timing.ipynb", 4)
src = [c.source for c in nb.cells if c.cell_type == "code"]
text = "\n".join(src)
text = text[:text.index("SCORES = {v: run(v) for v in VARIANTS}") + len("SCORES = {v: run(v) for v in VARIANTS}")]
text = "\n".join(l for l in text.splitlines() if not l.startswith("%"))
exec(compile(text, "nb1", "exec"), globals())
exec(compile([s for s in src if "def decode_unit" in s][0], "nb2", "exec"), globals())

# ---- the fine-tuned restorer on the same gaps
from safetensors.torch import load_file as _lf
rdir = f"{O}/pause_model/restorer"
info = json.load(open(f"{rdir}/labels.json")); assert info["kind"] == "restorer"
class FT: pass
ft = FT(); ft.name = "finetuned"; ft.labels, ft.slots, ft.bias = info["labels"], info["slots"], info["bias"]; ft.C = len(ft.labels); ft.lidx = {u: i for i, u in enumerate(ft.labels)}
ftcfg = BertConfig.from_pretrained(rdir); ftcfg._attn_implementation = "eager"
class Restorer(nn.Module):
    def __init__(self):
        super().__init__(); self.encoder = BertModel(ftcfg, add_pooling_layer=False); self.head = nn.Linear(ftcfg.hidden_size, ft.C * ft.slots)
rm = Restorer(); miss, unexp = rm.load_state_dict(_lf(f"{rdir}/model.safetensors"), strict=False); assert not miss, miss
rm.to(device).eval()
@torch.no_grad()
def ft_scores(wls, bs=48):
    out = []
    for a in range(0, len(wls), bs):
        items = [encode_w(w) for w in wls[a:a + bs]]; ids, mask = pad_batch(items)
        lg = rm.head(rm.encoder(input_ids=ids, attention_mask=mask).last_hidden_state)
        for b, (_, pos) in enumerate(items): out.append(lg[b, pos].reshape(len(pos), ft.slots, ft.C).float().cpu().numpy())
    return np.concatenate(out)
V["finetuned"] = ft; SCORES["finetuned"] = ft_scores([d["words"] for d in DATA])
print("fine-tuned scores", SCORES["finetuned"].shape, "bias", ft.bias)

import pandas as pd
cats = json.load(gzip.open(f"{O}/gapcats.json.gz", "rt")); GC = [g for w in cats for g in w]; assert len(GC) == G
removed = np.array([g["removed"] > 0 for g in GC]); noise = np.array([g["noise"] > 0 for g in GC])
P = EXTRA["pause"]; has_gap = P[:, 8] > 0
gold_ins = np.array([bool(x) for x in GOLD]); m = SCORED & NONFINAL
gp = np.array([GC[i]["gap"] if GC[i]["gap"] is not None else np.nan for i in range(G)])
cat = np.where(~has_gap, "no time gap", np.where(removed & ~noise, "time gap: removed word(s)", np.where(removed & noise, "time gap: removed word(s) and noise",
      np.where(noise, "time gap: noise only", "time gap: silence only"))))
CATS = ["no time gap", "time gap: removed word(s)", "time gap: removed word(s) and noise", "time gap: noise only", "time gap: silence only"]
pd.set_option("display.width", 250, "display.max_columns", 30)
from sklearn.metrics import roc_auc_score
rows, short = [], {"no time gap": "none", "time gap: removed word(s)": "removed", "time gap: removed word(s) and noise": "removed+noise", "time gap: noise only": "noise", "time gap: silence only": "silence"}
rule_pred = has_gap & SCORED; tp = (rule_pred & gold_ins).sum()
Pr, Rr = tp / rule_pred.sum(), tp / (gold_ins & SCORED).sum(); RULEF1 = 2 * Pr * Rr / (Pr + Rr)
for v in ["text", "duration", "pause", "finetuned"]:
    S = SCORES[v]; ins = inserted(v, S); sc = pos_score(S); mm = metrics(v, S)
    fp = m & ins & ~gold_ins
    row = {"model": v, "bias": V[v].bias, "gap_F1": mm["gap_F1"], "gap_P": mm["gap_P"], "gap_R": mm["gap_R"], "typed_F1": mm["typed_F1"],
           "rule F1 (time gap>20ms)": RULEF1}
    for c in CATS:
        k = m & (cat == c); row[f"inserts: {short[c]}"] = ins[k].mean(); row[f"share of false ins: {short[c]}"] = (fp & (cat == c)).sum() / max(fp.sum(), 1)
    tg = m & has_gap
    A = lambda y, s, k: float(roc_auc_score(y[k], s[k])) if 0 < y[k].sum() < k.sum() else float("nan")
    row["AUC insertion vs none, time-gap gaps"] = A(gold_ins, sc, tg); row["AUC all gaps"] = A(gold_ins, sc, m)
    row["AUC insertion vs none, no-time-gap gaps"] = A(gold_ins, sc, m & ~has_gap)
    row["AUC removed vs silence/noise, time-gap gaps"] = A(removed, sc, tg)
    # insertion vs silence only
    k = m & has_gap & ((cat == "time gap: silence only") | removed); row["AUC removed vs silence only"] = A(removed, sc, k)
    # inserts by gap length among silence-only gaps
    for lo, hi in [(0.02, 0.25), (0.25, 1.0), (1.0, 100)]:
        kk = m & (cat == "time gap: silence only") & (gp > lo) & (gp <= hi); row[f"silence {lo}-{hi}s inserts"] = ins[kk].mean()
    rows.append(row)
res = pd.DataFrame(rows).set_index("model").T; print(res.round(3).to_string()); res.to_csv(f"{O}/split_all_models.csv")
# inserts on inside-utterance silence gaps at sentence starts vs inside
for v in ["text", "duration", "pause", "finetuned"]:
    ins = inserted(v, SCORES[v])
    print(v, "silence-only gaps at utterance start:", round(float(ins[m & (cat == 'time gap: silence only') & ~INSIDE].mean()), 3), "inside:", round(float(ins[m & (cat == 'time gap: silence only') & INSIDE].mean()), 3),
          "| n start", int((m & (cat == 'time gap: silence only') & ~INSIDE).sum()))
    kk = m & ~has_gap & ~INSIDE; print("   no-time-gap gaps at utterance start:", int(kk.sum()), "gold ins rate", round(float(gold_ins[kk].mean()), 3), "model inserts", round(float(ins[kk].mean()), 3))
    kk = m & ~has_gap & INSIDE; print("   no-time-gap gaps inside utterances:", int(kk.sum()), "gold ins rate", round(float(gold_ins[kk].mean()), 4), "model inserts", round(float(ins[kk].mean()), 3))
print("\nFALSE INSERTIONS by category x position (count; share of the model's false insertions)")
rows = []
for v in ["text", "duration", "pause", "finetuned"]:
    ins = inserted(v, SCORES[v]); fp = m & ins & ~gold_ins; tot = fp.sum()
    r = {"model": v, "false insertions": int(tot)}
    for c in ["no time gap", "time gap: noise only", "time gap: silence only"]:
        for pos, mk in [("start", ~INSIDE), ("inside", INSIDE)]:
            k = fp & (cat == c) & mk; r[f"{short[c]} {pos}"] = round(float(k.sum() / tot), 3)
    rows.append(r)
print(pd.DataFrame(rows).set_index("model").T.to_string())
rows = []
for v in ["text", "duration", "pause", "finetuned"]:
    ins = inserted(v, SCORES[v]); r = {"model": v}
    for c in ["no time gap", "time gap: noise only", "time gap: silence only"]:
        k = m & (cat == c) & INSIDE; r[f"inserts {short[c]}, inside utterances"] = round(float(ins[k].mean()), 3)
    k = m & (cat == "time gap: removed word(s)") & INSIDE; r["inserts removed, inside"] = round(float(ins[k].mean()), 3)
    k = m & (cat == "time gap: removed word(s)") & ~INSIDE; r["inserts removed, start"] = round(float(ins[k].mean()), 3)
    rows.append(r)
print(pd.DataFrame(rows).set_index("model").T.to_string())
print("counts inside:", {c: int((m & (cat == c) & INSIDE).sum()) for c in CATS}, "start:", {c: int((m & (cat == c) & ~INSIDE).sum()) for c in CATS})
