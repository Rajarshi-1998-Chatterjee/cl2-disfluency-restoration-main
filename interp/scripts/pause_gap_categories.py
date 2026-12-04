import sys, gzip, json
sys.path.insert(0, "src")
from disfluency import tasks
from disfluency.data import read_jsonl
SRC = "/private/tmp/claude-501/-Users-rajarshichatterjee-Desktop-CL2-Project-cl2-disfluency-restoration-main/990fbe06-819d-477c-8f0f-1b9b8aa3f95c/scratchpad/processed_new/swb_tokens.jsonl.gz"
cats = []          # per window: list of dicts per gap
for side in read_jsonl(SRC):
    if tasks.split_of(side["conv"]) != "test": continue
    toks = side["tokens"]
    kept = [k for k, t in enumerate(toks) if t["kind"] != "NOISE" and t["label"] not in tasks.REMOVABLE]
    words = tasks.side_words(side)
    offset = 0
    for ex in tasks.restoration_examples(words, 50):
        n = len(ex["words"]); wc = []
        for i in range(n + 1):
            a = kept[offset + i - 1] if offset + i - 1 >= 0 else -1
            b = kept[offset + i] if offset + i < len(kept) else len(toks)
            between = toks[a + 1:b]
            rem = [t for t in between if t["kind"] != "NOISE" and t["label"] in tasks.REMOVABLE]
            noi = [t for t in between if t["kind"] == "NOISE"]
            rem_time = sum(max(t["end"] - t["start"], 0) for t in rem if t.get("start") is not None)
            wc.append({"removed": len(rem), "noise": len(noi), "other": len(between) - len(rem) - len(noi),
                       "removed_time": rem_time,
                       "gap": (toks[b]["start"] - toks[a]["end"]) if 0 <= a and b < len(toks) else None})
        cats.append({"words": ex["words"], "gaps": wc}); offset += n
ev = [json.loads(l) for l in gzip.open("interp/restorer_eval_test.jsonl.gz", "rt")]
assert len(ev) == len(cats), (len(ev), len(cats))
assert all(e["words"] == c["words"] for e, c in zip(ev, cats)); print("aligned", len(ev), "windows")
json.dump([c["gaps"] for c in cats], gzip.open(f"{sys.argv[1]}/gapcats.json.gz", "wt"))
from collections import Counter
print(Counter((g["removed"] > 0, g["noise"] > 0, g["other"] > 0) for c in cats for g in c["gaps"]))
