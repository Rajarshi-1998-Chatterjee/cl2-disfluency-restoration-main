# Interpretability of the restorer, Question 3: where does it insert, and what?

Model: `restorer/` in `imradhe/cl2-disfluency-restoration-models`: `bert-base-uncased` plus one linear head. The input is a cleaned transcript (fillers, repetitions, repairs, false starts and partial words removed), with a `[SEP]` between utterances. For each gap (in front of every word, plus the window end) the head reads the representation of the word to the right and predicts up to 3 insertions from about 330 classes: `<none>`, typed literals (`FILLER_HESITATION|uh`), copy pointers (`REPETITION|=COPY0/1/2`, also for repair and false start, meaning "insert a copy of the 1st/2nd/3rd following word"), partial-word prefixes and `<unk>` classes. The stored insertion bias is 2.0 (bias 0 is conservative). The project's own test results: typed-word F1 16.39, gap F1 49.14, word error rate 19.53 at the default bias (14.78 at bias 0, 14.89 for leaving the text unchanged).

**Status: re-run on the project's real test windows.** This report replaces the first version, which used a converted sample without utterance boundaries (gap F1 0.27, typed F1 0.10) and contained only 4 repair gaps and no false starts. The re-run reproduces the project's reported scores (Finding 1), so the numbers below are on the same footing as the project's. Section "Changes from the first version" lists what the first run got wrong.

## Research question

The study is a mechanistic interpretability analysis of the two models in the repository, the tagger and the restorer, in four questions: **Q1** how the tagger finds repetitions, repairs and false starts; **Q2** whether the tagger implements the labelling rules or uses shortcuts (both in `reports/interp_q1_tagger_repairs.md`); **Q3** how the restorer decides where to insert and what to insert (this report); **Q4** how the two fine-tuned encoders differ from each other and from the pretrained BERT (`reports/interp_q4_compare_encoders.md`). Question 5 (what fine-tuning added, with the frozen-BERT tagger as a control) is in `reports/interp_q5_frozen_tagger.md`.

**Q3 asks:** the restorer predicts, for each gap, whether something was removed and what. Which information does the decision "insert here" use (gap detection), how does the choice of the inserted word or type work (word choice), and what role do the copy pointers play (does the restorer copy any following word, or does the decision to repeat depend on the word)? It also asks which attention heads carry the insertions and whether they are specific to an insertion type. The parts of the notebook map to these as follows: **A** what it produces by type, **A2** how much the utterance boundaries matter, **B0/B** gap detection (utterance starts, lookup baselines, context masking), **B′** copy pointers (replacing the following word), **C** heads (mean-ablation with held-out test).

## Summary

The restorer finds *where* something was removed fairly well and rarely says *what*. Two things drive the decision to insert:

* **Utterance boundaries.** Utterance starts are 7% of gaps but hold 44% of the gold insertions, and backchannels are almost entirely there (1,251 of 1,266). Backchannel detection is the boundary: the restorer's AUC (0.986) equals that of a rule that looks only at the utterance start (0.977). Removing the `[SEP]` from the same windows costs 0.10 of gap F1 (0.491 to 0.387).
* **Local context.** Inside utterances, and for fillers and repetitions, the restorer beats the best lookup that knows the next word and the utterance start (AUC 0.882 against 0.807). Most of that comes from the immediate neighbours (±1 word); wider context adds about 0.035 AUC.

The choice of *what* is weak: of gold hesitation gaps 0.28 get the exact unit, of discourse markers 0.15, of repetitions 0.18 (all through pointers), and for repairs and false starts the right type is never chosen (0 of 219 and 0 of 91), although something is inserted about half the time. The decision to repeat depends on the identity of the next word: the pointer is never chosen for a novel word. The few correct insertions depend on a small set of heads, with L7H4 in the top six of five of the six insertion groups and L6H11 and L6H3 in three; these heads are not the tagger's.

## Notebook and data

| Notebook | Outputs |
|---|---|
| `notebooks/mech_interp_restorer_q3b_boundaries.ipynb` (this report) | `interp/interp_outputs_q3b_boundaries/` |
| `notebooks/mech_interp_restorer_q3.ipynb` (first version, superseded) | `interp/interp_outputs_q3/` |

Evaluation windows: `interp/restorer_eval_test.jsonl.gz`, all 2,952 windows of the project's test split (conversations 4010–4153), 114,082 gaps of which 10,631 (9.3%) hold an insertion. They were built with the project's own `restoration_examples` and `durations.timed_examples` from the Switchboard transcripts (OpenSLR SLR5, checksum verified against `data/MANIFEST.md`), with the labels rebuilt by the labelling code in `old_code_backup_2026-11-20.tar.gz`. The rebuilt label counts equal the project's stored `data/processed/label_stats.json` for all 11 labels (3,131,723 tokens), so the labelling code is the one that produced the training labels. The notebook's `[SEP]` placement gives the same token IDs as the project's `Encoder` on all 2,952 windows. The gold units are the project's (`REPETITION|=COPY0`, `FILLER_HESITATION|uh`, ...).

Methods: scores at several insertion biases; recall by gold type; the same windows with and without `[SEP]` between utterances; ROC area (AUC) of "gap has an insertion" against "no insertion" with lookup baselines and with the context around each gap masked step by step; replacing the word to the right of a repetition gap by other words; mean-ablation of each of the 144 heads (score: log-probability of the gold class in slot 1), with head selection on even windows and ablation tests on odd windows against five random head sets of the same size, with 95% bootstrap intervals over windows.

## Findings

### 1. The scores reproduce the project's (all test windows)

| Bias | Gap P / R / F1 | Typed-word P / R / F1 |
|---|---|---|
| 0 | 0.763 / 0.068 / 0.126 | 0.338 / 0.017 / 0.033 |
| 1 | 0.637 / 0.303 / 0.411 | 0.254 / 0.071 / 0.111 |
| 2.0 (default) | **0.439 / 0.557 / 0.491** | **0.177 / 0.153 / 0.164** |
| 3 | 0.283 / 0.774 / 0.414 | 0.118 / 0.249 / 0.160 |

The project reports gap 43.93 / 55.74 / 49.14 and typed 17.68 / 15.28 / 16.39 at the default bias, and 76.27 / 6.85 / 12.57 and 33.79 / 1.73 / 3.29 unadjusted: all match to the third digit. The loading, the encoding and the decoding in the notebook are therefore the project's.

### 2. What it produces (default bias, share of gold gaps by the type of the first unit)

| Gold type | Gaps | Inserts anything | Right type in slot 1 | Exact unit | Gold uses pointer | Predicted pointers |
|---|---|---|---|---|---|---|
| hesitation | 3,543 | 0.56 | 0.38 | 0.28 | – | 0.05 |
| discourse marker | 2,369 | 0.67 | 0.27 | 0.15 | – | 0.06 |
| backchannel | 1,266 | 0.90 | 0.53 | 0.19 | – | 0.04 |
| repetition | 2,528 | 0.35 | 0.18 | 0.18 | 0.98 | 0.18 |
| repair | 219 | 0.47 | **0.00** | **0.00** | 0.94 | 0.12 |
| false start | 91 | 0.51 | **0.00** | **0.00** | 0.10 | 0.12 |
| no insertion | 103,451 | 0.074 inserts | – | – | – | – |

* For repetitions, every correct prediction is a pointer (exact unit 0.175, right type 0.178).
* Backchannel gaps get an insertion nine times in ten and the right type about half the time; the first run's "almost never the right type" (0.03) came from the missing boundaries.
* The restorer never produces the right type for repairs or false starts, the two classes whose gold units are mostly pointers; it still inserts something into about half of those gaps. The project's README states that repairs and false starts are never restored; this is the same fact seen per gap. What it inserts there was not saved.

### 3. The utterance boundaries (A2 and B0)

Same windows, with and without the `[SEP]` between utterances:

| Input | Bias | Gap F1 | Typed F1 | Backchannel gaps with any insertion | Hesitation | Repetition |
|---|---|---|---|---|---|---|
| with boundaries | 2.0 | 0.491 | 0.164 | 0.90 | 0.56 | 0.35 |
| boundaries removed | 2.0 | 0.387 | 0.123 | 0.44 | 0.36 | 0.26 |
| with boundaries | 0 | 0.126 | 0.033 | 0.20 | 0.06 | 0.015 |
| boundaries removed | 0 | 0.040 | 0.011 | 0.04 | 0.02 | 0.004 |

Gaps at utterance starts against inside utterances:

| Gaps | n | Gold insertion rate | Predicted insertion rate | AUC (insertion vs none) |
|---|---|---|---|---|
| utterance start | 8,087 | 0.575 | 0.823 | 0.708 |
| inside an utterance | 105,995 | 0.056 | 0.065 | 0.820 |

* Utterance starts hold 4,651 of the 10,631 insertions (44%) in 7% of the gaps: nearly all backchannels (1,251 of 1,266), 1,491 hesitations, 1,295 discourse markers, 413 repetitions.
* At starts, the restorer predicts an insertion at 82% of gaps against a gold rate of 58%, and its ranking among starts is weaker (AUC 0.71) than inside utterances (0.82).
* Removing the boundaries cuts typed F1 by a quarter and gap F1 by a fifth at the default bias, and most of the unadjusted recall (gap recall 0.068 to 0.021).

### 4. Gap detection: boundary, next word and context

AUC of insertion against none on the odd-numbered windows (lookups fitted on the even ones):

| Model | All | Hesitation | Discourse marker | Backchannel | Repetition | Repair | False start |
|---|---|---|---|---|---|---|---|
| restorer | **0.882** | 0.879 | 0.923 | 0.986 | 0.816 | 0.849 | 0.914 |
| right word + utterance start | 0.807 | 0.778 | 0.844 | 0.984 | 0.749 | 0.804 | 0.824 |
| left + right word | 0.760 | 0.721 | 0.790 | 0.870 | 0.745 | 0.749 | 0.863 |
| right word only | 0.721 | 0.672 | 0.743 | 0.820 | 0.731 | 0.764 | 0.806 |
| utterance start only | 0.704 | 0.697 | 0.761 | 0.977 | 0.565 | 0.603 | 0.671 |

* Utterance start information alone gives 0.704 and, added to the right word, raises the lookup from 0.721 to 0.807. About half of the restorer's advantage over a plain word lookup is therefore the boundary.
* Over the strongest lookup the restorer still gains 0.075 overall: hesitation +0.10, discourse marker +0.08, repetition +0.07, false start +0.09, repair +0.05. For backchannels it gains nothing (0.986 against 0.984): the boundary explains it.

Masking the context (every word outside a window replaced by `[MASK]`; the word to the right is always kept; the `[SEP]` boundaries stay visible; sample of 400 gaps with an insertion and 400 without):

| Context kept | All insertions | Hesitation | Discourse marker | Repetition | Repair |
|---|---|---|---|---|---|
| right word only (±0) | 0.782 | 0.806 | 0.827 | 0.685 | 0.751 |
| ±1 word | 0.849 | 0.874 | 0.896 | 0.776 | 0.843 |
| ±2 | 0.858 | 0.878 | 0.903 | 0.783 | 0.837 |
| ±3 | 0.862 | 0.878 | 0.906 | 0.789 | 0.840 |
| ±5 | 0.870 | 0.888 | 0.909 | 0.799 | 0.847 |
| ±10 | 0.879 | 0.893 | 0.915 | 0.817 | 0.837 |
| full window | 0.885 | 0.894 | 0.920 | 0.838 | 0.848 |
| left side only | 0.845 | 0.873 | 0.889 | 0.766 | 0.776 |
| right side only | 0.824 | 0.825 | 0.858 | 0.765 | 0.803 |

(Backchannel values are 0.95–0.99 at every setting; false start has too few gaps in the sample to score.)

The largest step is from the right word alone to ±1 (+0.067); everything beyond ±1 adds a further 0.036. Both sides contribute (left only 0.845, right only 0.824, both 0.885). With only the right word kept, the restorer (0.782) falls below the lookup that knows the word and the start (0.807), probably because masked text is unlike its training input.

### 5. The decision to copy depends on which word follows

Gaps whose gold unit is `REPETITION|=COPY0` (2,474). The word to the right was replaced and the share of gaps where the restorer still predicts `REPETITION|=COPY0` was measured:

| Word to the right | Predicts `REPETITION|=COPY0` | Inserts anything | Mean P(COPY0) |
|---|---|---|---|
| original | 0.179 | 0.345 | 0.069 |
| another common word (`the`, `and`, `that`, `it`, `to`, `is`, `a`, `i`) | 0.247 | 0.450 | 0.083 |
| nonce word (`blicket`, `florp`, ...) | **0.0004** | 0.498 | 0.012 |

The pointer is chosen more often for common function words and essentially never for a novel word (1 of 2,474), so whether to repeat is decided from the word's identity before anything is copied. This replicates the first run (0.155, 0.245, 0.000) on four times as many gaps. The copy operation itself never fires on novel words and could not be tested. The model inserts something at gaps before nonce words more often than before the original word (0.50 against 0.35); I did not break this down by type.

### 6. Heads: few, mid-layer, partly shared across types

For each group (up to 150 gaps each of hesitation, discourse marker, backchannel, repetition, repair, false start, and gaps with no insertion), top heads selected on even windows:

| Group | Top heads (even windows) | Largest single-head drop in log P |
|---|---|---|
| hesitation | L7H4, L6H11, L6H3, L8H7, L8H11, L7H5 | 0.10 |
| discourse marker | L7H4, L6H11, L6H3, L9H10, L10H9, L1H4 | 0.11 |
| backchannel | L7H0, L3H11, L10H1, L8H4, L3H5, L1H4 | 0.14 |
| repetition | L9H6, L8H1, L7H4, L9H11, L8H11, L11H8 | 0.08 |
| repair | L9H11, L8H1, L7H4, L8H8, L8H11, L8H0 | 0.08 |
| false start | L7H4, L8H8, L9H11, L6H3, L6H11, L7H11 | 0.19 |
| no insertion | L3H9, L4H11, L4H5, L5H7, L0H6, L4H3 | 0.002 |

* **L7H4** is in the top six of hesitation, discourse marker, repetition, repair and false start. **L6H11 and L6H3** are in hesitation, discourse marker and false start. These recur from the first run (L6H11, L7H4, L7H0, L6H3), which now holds with the boundaries in place.
* There is a second cluster in layers 8–9 (L8H1, L8H11, L9H11, L9H6, L8H8) that appears in the top six of repetition and repair (L8H1, L8H11, L9H11 in both) and partly of false start (L8H8, L9H11), the classes whose gold units are mostly copies. Backchannel has its own early and top heads (L7H0, L3H11, L10H1), consistent with its being a boundary-driven decision.
* Only 0–1 of each group's top-10 heads are among the tagger's top-10 from Q1: the restorer and the tagger use different heads. The overlap matrix of the groups was printed to the console and not saved, so the cluster reading rests on the top-six lists.
* No single head matters much (largest drop 0.19 in log-probability).

Held-out ablation (odd windows; recall of the gold class in slot 1; drop with the top-*k* heads removed against five random sets of size *k*; 95% interval over windows):

| Group | Test gaps | Recall, no ablation | Drop, top-5 | Drop, top-20 | Drop, random-20 |
|---|---|---|---|---|---|
| hesitation | 83 | 0.29 | 0.12 [0.06, 0.19] | 0.16 [0.07, 0.24] | 0.03 [−0.01, 0.07] |
| discourse marker | 76 | 0.11 | 0.03 [−0.03, 0.09] | 0.08 [0.03, 0.15] | 0.01 [−0.03, 0.05] |
| backchannel | 71 | 0.15 | 0.04 [−0.03, 0.12] | 0.15 [0.07, 0.24] | 0.02 [−0.02, 0.07] |
| repetition | 86 | 0.20 | 0.07 [0.02, 0.13] | 0.13 [0.06, 0.20] | 0.01 [−0.02, 0.05] |
| repair | 68 | 0.00 | – | – | – |
| false start | 40 | 0.00 | – | – | – |
| no insertion (share staying empty) | 80 | 0.96 | 0.00 | 0.03 [0.00, 0.06] | 0.01 [0.00, 0.03] |

Removing 20 heads takes away most of the recall for hesitations (0.16 of 0.29), backchannels (0.15 of 0.15), repetitions (0.13 of 0.20) and discourse markers (0.08 of 0.11), while random heads change almost nothing; the discourse-marker and backchannel effects, which were within noise in the first run, are now clear. For repair and false start the restorer never produces the right class, so recall is zero and the ablation cannot test their heads; their heads in the table were ranked by log-probability only. For the no-insertion group, ablation makes the model insert slightly more, so the heads also help hold insertions back.

## Interpretation

1. **Where versus what.** The restorer has a usable sense of where fillers and repetitions occur, using the utterance boundary and the immediate neighbours, but it rarely selects the right filler or repeated word, and never the right type for repairs and false starts. This fits the project's reported gap F1 (49) against typed-word F1 (16).
2. **Much of "where" is the utterance boundary.** For backchannels the decision is the boundary; for fillers about half of the gain over a plain lookup is the boundary and the rest comes from the neighbouring words. At starts the restorer over-inserts (82% against 58%), so it is not telling starts with an insertion from starts without one very well (AUC 0.71).
3. **Repetition is lexical-prior driven.** The pointer classes make the output independent of the word list, but the decision to use them is not: it is made for common function words and not for unknown words.
4. **A shared insertion mechanism, in two clusters.** The same few mid-layer heads (L7H4, L6H11, L6H3) matter for fillers and for the copy classes; a layer 8–9 cluster (L8H1, L8H11, L9H11, L8H8) appears for the copy classes. Whether they decide "insert here" or relay the right word's representation to the head is not tested.

## Changes from the first version

| First version | Now |
|---|---|
| Gap F1 0.27, typed F1 0.10 | 0.491 and 0.164: the project's numbers |
| Backchannel right type 0.03, exact 0.01 ("probably from missing turn boundaries") | right type 0.53, exact 0.19; the boundary explanation was right |
| Gap-detection AUC 0.79 against 0.70 for a right-word lookup: "context adds 0.09" | 0.882 against 0.721 for the right word alone, but 0.807 for a lookup that also knows the utterance start; about half the earlier gain was the boundary |
| "The decision uses many words, not just the neighbours" | most of the gain comes from ±1 word; wider context adds 0.036 |
| Repair and false start not evaluated (4 repair gaps, no false starts) | 219 and 91 gaps: never the right type |
| Discourse-marker and backchannel head effects within noise | clear (0.08 and 0.15 drops of recall) |
| Pointer test on 601 gaps | 2,474 gaps, same result |

## Limits

* **One model, rule-derived labels.** A circuit that reproduces the labelling is not evidence of agreement with human annotation.
* **Held-out groups are small** (40–86 gaps per group), and bootstrap intervals resample windows while gaps within a window are not independent.
* **Repair and false-start heads** were ranked by log-probability but cannot be validated by recall, because the restorer never produces those classes.
* **Heads** are ranked one at a time and mean-ablated; heads that matter only jointly can be missed. The head-group overlap matrix and saved figures were not inspected for this report.
* **Context masking keeps the utterance boundaries** visible while replacing the words by `[MASK]`, so the ±0 row includes the boundary information. Masked text is also unlike the training input.
* **What the restorer inserts** for repair and false-start gaps, and before nonce words, was not saved.
* **Weak model.** Most baseline recalls are 0.1–0.3, so ablation effects are small in absolute terms.

## Suggested next steps

* The frozen-BERT restorers with timing inputs are analysed in `reports/interp_q3c_timing_restorers.md` (the pause restorer's advantage is the alignment time gap).

* **Which type each gap gets filled with** for repair and false-start gaps, and before nonce words (the extra insertions, 0.50).
* **Per-head patching with minimal pairs** for L7H4, L6H11 and L6H3, as in the tagger work, to learn what they contribute; and ablation tests for the repair and false-start head groups using a log-probability measure.
* **Boundary as a feature:** patch the `[SEP]` positions to see which heads read the boundary for backchannels.
* **Timing restorers** (`timing_restorer/` in the repository): input attribution (word before, word after, utterance flag, durations, pause) on the same windows, which carry the word times.
