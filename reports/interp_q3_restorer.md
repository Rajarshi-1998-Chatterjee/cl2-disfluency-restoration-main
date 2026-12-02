# Interpretability of the restorer, Question 3: where does it insert, and what?

Model: `restorer/` in `imradhe/cl2-disfluency-restoration-models`: `bert-base-uncased` plus one linear head. The input is a cleaned transcript (fillers, repetitions, repairs, false starts and partial words removed). For each gap (in front of every word, plus the window end) the head reads the representation of the word to the right and predicts up to 3 insertions from about 330 classes: `<none>`, typed literals (`FILLER_HESITATION|uh`), copy pointers (`REPETITION|=COPY0/1/2`, also for repair and false start, meaning "insert a copy of the 1st/2nd/3rd following word"), partial-word prefixes and `<unk>` classes. The stored insertion bias is 2.0 (bias 0 is conservative). The project's own test results: typed-word F1 16.39, gap F1 49.14, word error rate 19.53 at the default bias (14.78 at bias 0, 14.89 for leaving the text unchanged).

**Status: first results, with a data limitation (see Limits).** The evaluation windows I used have no utterance boundaries, which the model was trained with, and my scores are well below the project's reported ones. Relative comparisons within this analysis are more reliable than absolute levels; the backchannel results are the least reliable.

## Research question

The study is a mechanistic interpretability analysis of the two models in the repository, the tagger and the restorer, in four questions: **Q1** how the tagger finds repetitions, repairs and false starts; **Q2** whether the tagger implements the labelling rules or uses shortcuts (both in `reports/interp_q1_tagger_repairs.md`); **Q3** how the restorer decides where to insert and what to insert (this report); **Q4** how the two fine-tuned encoders differ from each other and from the pretrained BERT (`reports/interp_q4_compare_encoders.md`).

**Q3 asks:** the restorer predicts, for each gap, whether something was removed and what. Which information does the decision "insert here" use (gap detection), how does the choice of the inserted word or type work (word choice), and what role do the copy pointers play (does the restorer copy any following word, or does the decision to repeat depend on the word)? It also asks which attention heads carry the insertions and whether they are specific to an insertion type. The parts of the notebook map to these as follows: **A** what it produces by type, **B** gap detection (lookup baselines and context masking), **B′** copy pointers (replacing the following word), **C** heads (mean-ablation with held-out test).

## Summary

The restorer finds *where* something was removed moderately well and rarely says *what*. Its gap detection is better than a lookup on the right-hand word, using context from many words around the gap. The few correct insertions depend on a small set of mid-layer heads (layers 6–9) that are largely shared across insertion types, and these heads are different from the tagger's. The decision to insert a copy (repetition) depends on the identity of the following word: it is never made for a word the model does not know, so the copy operation itself could not be tested.

## Notebook and data

| Notebook | Outputs |
|---|---|
| `notebooks/mech_interp_restorer_q3.ipynb` | `interp/interp_outputs_q3/` |

Evaluation windows: `interp/restorer_eval_sample.jsonl.gz`, 1,500 windows drawn at random from `data/seq2/test.jsonl.gz` (about 28,000 scored gaps, about 2,300 with insertions). The file is a conversion from the project's older slot format into the restorer's unit format: `FIL:word` and `W:word` became literals and `COPY_R1/2/3` became `=COPY0/1/2` (my reading of the format, not verified). Gaps that could not be converted exactly (partial-word units, copies of four or more words or to the left, unknown units, more than three units) were not scored.

Methods: scores at several insertion biases; recall by gold type; ROC area (AUC) of "gap has an insertion" against "no insertion" with lookup baselines and with the context around each gap masked step by step; replacing the word to the right of a repetition gap by other words; mean-ablation of each of the 144 heads (score: log-probability of the gold class in slot 1), with head selection on even windows and ablation tests on odd windows against five random head sets of the same size, with 95% bootstrap intervals over windows.

## Findings

### 1. Scores (all windows)

| Bias | Gap P / R / F1 | Typed-word P / R / F1 |
|---|---|---|
| 0 | 0.19 / 0.01 / 0.03 | 0.13 / 0.01 / 0.01 |
| 1 | 0.20 / 0.10 / 0.13 | 0.09 / 0.03 / 0.05 |
| 2.0 (default) | 0.22 / 0.34 / 0.27 | 0.09 / 0.11 / 0.10 |
| 3 | 0.20 / 0.66 / 0.30 | 0.08 / 0.24 / 0.12 |

About 8% of gaps have an insertion, so a gap precision of 0.22 is roughly 2.7 times chance. Compared with the reported test numbers (gap F1 49.14, typed F1 16.39 at the default bias), the scores here are lower; the missing utterance boundaries and my conversion are the likely reasons, but I cannot separate them.

### 2. What it produces (default bias, share of gold gaps)

| Gold type of the first unit | Gaps | Inserts anything | Right type in slot 1 | Exact unit |
|---|---|---|---|---|
| hesitation | 860 | 0.35 | 0.24 | 0.18 |
| discourse marker | 528 | 0.41 | 0.20 | 0.09 |
| backchannel | 252 | 0.32 | 0.03 | 0.01 |
| repetition | 601 | 0.28 | 0.16 | 0.16 |
| no insertion | 25,698 | 0.105 inserts | – | – |

* For hesitations, when the type is right the word is usually right too (0.18 of 0.24, e.g. `uh` against `um`).
* For repetitions, all correct predictions are pointers.
* Backchannel gaps get an insertion about a third of the time, but almost never of the right type. This is probably a result of missing turn boundaries.
* Only 4 repair gaps and no false-start gaps remained in the sample after conversion, so the repair and false-start types could not be evaluated.

### 3. Gap detection uses context from many words around the gap

AUC of insertion against none, on the odd-numbered windows (lookups fitted on the even ones):

| Model | All | Hesitation | Discourse marker | Backchannel | Repetition |
|---|---|---|---|---|---|
| restorer | 0.79 | 0.78 | 0.84 | 0.80 | 0.76 |
| lookup on the right word | 0.70 | 0.65 | 0.74 | 0.79 | 0.70 |
| lookup on left and right words | 0.71 | 0.67 | 0.75 | 0.80 | 0.71 |

Context adds about 0.09 AUC overall: most for hesitations (0.13) and discourse markers (0.10), little for backchannels (0.01).

Masking the context (every word outside a window replaced by `[MASK]`; the word to the right of the gap is always kept; sample of 400 gaps with an insertion and 400 without):

| Context kept | All insertions |
|---|---|
| right word only (±0) | 0.67 |
| ±1 word | 0.73 |
| ±2 | 0.77 |
| ±3 | 0.78 |
| ±5 | 0.79 |
| ±10 | 0.80 |
| full window | 0.80 |
| left side only | 0.74 |
| right side only | 0.71 |

The decision uses many words, not just the neighbours; the left context is slightly more informative than the right. With only the right word kept, the restorer (0.67) falls below the lookup (0.70), probably because masked text is unlike its training input.

### 4. The decision to copy depends on which word follows

Gaps whose gold unit is `REPETITION|=COPY0` (601). The word to the right was replaced and the share of gaps where the restorer still predicts `REPETITION|=COPY0` was measured:

| Word to the right | Predicts `REPETITION|=COPY0` | Inserts anything |
|---|---|---|
| original | 0.155 | 0.28 |
| another common word (`the`, `and`, `that`, `it`, `to`, `is`, `a`, `i`) | 0.245 | 0.41 |
| nonce word (`blicket`, `florp`, ...) | 0.000 | 0.42 |

The pointer is chosen more often for common function words and never for a novel word, so whether to repeat is decided from the word's identity before anything is copied. The copy operation itself never fires on novel words and could not be tested. The model still inserts something at gaps before nonce words (0.42 against 0.28); I did not break this down by type.

### 5. Heads: few, mid-layer, shared across types

For each group (up to 150 gaps each of hesitation, discourse marker, backchannel, repetition, and gaps with no insertion), top heads selected on even windows:

| Group | Top heads (even windows) | Largest single-head drop in log P |
|---|---|---|
| hesitation | L6H11, L7H4, L7H0, L6H3, L8H11, L7H9 | 0.13 |
| discourse marker | L6H11, L7H4, L6H3, L8H1, L6H9, L3H5 | 0.20 |
| backchannel | L7H0, L6H11, L5H10, L7H4, L6H9, L7H11 | 0.21 |
| repetition | L9H6, L8H1, L8H11, L9H11, L7H4, L7H0 | 0.09 |
| no insertion | L4H3, L4H6, L4H11, L7H2, L5H3, L0H10 | 0.004 |

L7H4, L7H0 and L6H11 appear across the insertion types, which suggests one shared "insert something here" mechanism, not one per type. Only 0–1 of each insertion type's top-10 heads are among the tagger's top-10 heads from Q1 (2 for the no-insertion group), so the restorer and the tagger use different heads. The overlap between the groups' top-10 sets was printed to the notebook console and is not in the saved files, so this reading rests on the top-6 lists above. No single head matters much (largest drop 0.21 in log-probability).

Ablation test on odd windows (recall of the gold class in slot 1, drop with the top-*k* heads removed against five random sets of size *k*; 95% interval over windows):

| Group | Test gaps | Recall, no ablation | Drop, top-5 | Drop, top-20 | Drop, random-20 |
|---|---|---|---|---|---|
| hesitation | 66 | 0.12 | 0.06 [0.01, 0.13] | 0.11 [0.04, 0.18] | 0.01 [−0.03, 0.05] |
| discourse marker | 79 | 0.06 | 0.00 [−0.04, 0.04] | 0.05 [0.01, 0.10] | −0.01 [−0.05, 0.03] |
| backchannel | 88 | 0.01 | 0.00 | 0.01 [0.00, 0.03] | 0.00 |
| repetition | 83 | 0.18 | 0.05 [0.01, 0.10] | 0.13 [0.07, 0.21] | 0.01 [−0.02, 0.04] |
| no insertion (share staying empty) | 64 | 0.91 | 0.02 [0.00, 0.05] | 0.05 [0.00, 0.10] | 0.01 [−0.01, 0.04] |

Removing 20 heads takes away most of the (low) recall for hesitations and repetitions, while random heads change almost nothing. Backchannel recall is already close to zero. For the no-insertion group, ablation makes the model insert slightly more, so the heads also help hold insertions back.

## Interpretation

1. **Where versus what.** The restorer has a usable sense of where fillers and repetitions tend to occur (it beats a lexical lookup using wide context), but it rarely selects the right filler or the right repeated word. This fits the project's reported gap F1 (49) against typed-word F1 (16).
2. **Repetition is lexical-prior driven.** The pointer classes make the output independent of the word list, but the decision to use them is not: it is made for common function words and not for unknown words.
3. **A shared insertion mechanism.** The same few mid-layer heads matter for different insertion types, unlike the tagger, where early layers matched copies and late layers read cues. Whether they decide "insert here" or relay the right word's representation to the head is not tested.

## Limits

* **No utterance boundaries.** The model was trained with `[SEP]` between turns; the sample has none, so every window was fed as one utterance. This probably lowers scores, particularly for backchannels and discourse markers, which cluster at turn starts. My gap F1 (0.27) and typed F1 (0.10) are well below the reported 0.49 and 0.16.
* **Conversion.** The conversion from the older slot format drops partial-word and unusual copy units and was not verified, in particular the mapping `COPY_R1/2/3` → `=COPY0/1/2`. The sample contains only 4 repair gaps and no false-start gaps, so these classes were not evaluated, and the "repair / false start" head group in the notebook output rests on 4 gaps and is not reported here.
* **Held-out groups are small** (64–88 gaps per group), and bootstrap intervals resample windows but gaps within a window are not independent.
* **Heads** are ranked one at a time and mean-ablated; heads that matter only jointly can be missed.
* **Possible overlap with training data.** The sample is from the project's test split of the older data, but I cannot confirm that it is the restorer's test split.
* One model, rule-derived labels. Not seen: the saved figures and the group overlap matrix.

## Suggested next steps

* **Re-run with the model's real input format**: windows with utterance boundaries (the `starts` flags from the project's `restoration_examples`), and with the exact unit encoding including partial-word prefixes. This would settle how much of the gap to the reported scores is due to the data.
* **Which type each gap gets filled with before nonce words**: the extra insertions (0.42) may be hesitations before unfamiliar words.
* **Repair and false-start insertion**: needs a sample with enough of these gaps.
* **Per-head patching with minimal pairs** for the shared heads, as in the tagger work, to learn what L7H4, L7H0 and L6H11 contribute.
* **Question 4**: compare the two fine-tuned encoders directly.
