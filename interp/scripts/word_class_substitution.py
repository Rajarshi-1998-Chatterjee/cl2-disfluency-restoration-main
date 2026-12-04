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

import numpy as np, pandas as pd
cats = json.load(gzip.open(f"{O}/gapcats.json.gz", "rt")); GC = [g for w in cats for g in w]; assert len(GC) == G
removed = np.array([g["removed"] > 0 for g in GC]); noise = np.array([g["noise"] > 0 for g in GC])
gp = np.array([GC[i]["gap"] if GC[i]["gap"] is not None else np.nan for i in range(G)])
X = EXTRA["pause"]; has_gap = X[:, 8] > 0; m = SCORED & NONFINAL
REM = m & INSIDE & has_gap & removed & ~noise; SIL = m & INSIDE & has_gap & ~removed & ~noise
R = lambda mask: np.where(mask)[0]; rng = np.random.default_rng(0)
pd.set_option("display.width", 220, "display.max_columns", 30)
CONJ = ["so", "well", "but", "yeah", "and", "because"]; FUNC = ["it", "it's", "i", "a", "of", "in", "that's", "i'm"]
nextw = np.array([FOLLOW[g][0] if FOLLOW[g] else "" for g in range(G)])
MODELS = ["text", "duration", "pause", "finetuned"]
from collections import Counter
CNT = Counter(nextw[R(SIL | REM)])
def draw(cls, n, exclude=None):
    ws = [w for w in cls if CNT[w] > 0]; p = np.array([CNT[w] for w in ws], dtype=float); p /= p.sum()
    return [str(rng.choice(ws, p=p)) for _ in range(n)]
def patched_scores(gaps, new_words):
    # re-encode each window with the word after the gap replaced; return per-model scores of that gap only
    wl = []
    for g, nw in zip(gaps, new_words):
        d = DATA[WID[g]]; w = list(d["words"]); i = GI[g]; pre = SP if w[i].startswith(SP) else ""; w[i] = pre + nw; wl.append(w)
    vecs = embed_windows(wl)
    pv = np.stack([x[GI[g]] for g, x in zip(gaps, vecs)]); nv = np.stack([x[GI[g] + 1] for g, x in zip(gaps, vecs)])
    out = {v: run(v, pv, nv, EXTRA[v][gaps]) for v in ["text", "duration", "pause"]}
    allS = ft_scores(wl, bs=48)               # concatenated gaps of all windows
    offs = np.concatenate([[0], np.cumsum([len(w) + 1 for w in wl])])
    out["finetuned"] = np.stack([allS[offs[k] + GI[g]] for k, g in enumerate(gaps)])
    return out
def ins_rate(v, S): return float(inserted(v, S).mean())
rows = []
for gname, group, other, oname in [("silence before a conjunction/discourse starter", SIL, CONJ, "function word"), ("removed-word gaps before a conjunction/discourse starter", REM, CONJ, "function word"),
                                    ("silence before a pronoun/function word", SIL, FUNC, "conjunction"), ("removed-word gaps before a pronoun/function word", REM, FUNC, "conjunction")]:
    cls = CONJ if other is CONJ else FUNC; tgt = R(group & np.isin(nextw, cls))
    tgt = rng.choice(tgt, min(len(tgt), 1500), replace=False); tgt = [int(x) for x in tgt]
    swap_to = FUNC if cls is CONJ else CONJ
    base = {v: ins_rate(v, SCORES[v][tgt]) for v in MODELS}
    same = patched_scores(tgt, draw(cls, len(tgt)))
    diff = patched_scores(tgt, draw(swap_to, len(tgt)))
    for v in MODELS:
        rows.append({"gaps": gname, "n": len(tgt), "model": v, "original": base[v], "same-class word": ins_rate(v, same[v]), f"{oname} (other class)": ins_rate(v, diff[v])})
    print(gname, len(tgt), flush=True)
for r in rows:
    for k in list(r):
        if "(other class)" in k: r["other-class word"] = r.pop(k)
res = pd.DataFrame(rows); print(res.round(3).to_string()); res.to_csv(f"{O}/wordclass_substitution.csv", index=False)
