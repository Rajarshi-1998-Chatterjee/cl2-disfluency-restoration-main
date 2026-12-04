# Interpretability, Question 5: what did fine-tuning add? The frozen-BERT tagger as a control

Model: `frozen_tagger/` in `imradhe/cl2-disfluency-restoration-models`: a small classifier (LayerNorm, Linear 768 to 512, GELU, Dropout, Linear 512 to 10) on the **last-layer vectors of the untouched `bert-base-uncased`**, read at the first word-piece of each word, trained for 8 epochs. Only the classifier was trained. Its test results (from the project's `results/two_tasks_frozen/`): accuracy 95.9, macro F1 55.8, disfluency macro F1 51.1, binary F1 86.27, against binary F1 94.45 and macro F1 72.56 for the fine-tuned `tagger/`. The project's paper reports repetitions at 63.50 and repairs and false starts near 4 for the frozen model.

## Research questions

The study is a mechanistic interpretability analysis of the models in the repository, in five questions: **Q1** how the tagger finds repetitions, repairs and false starts; **Q2** whether it implements the labelling rules or uses shortcuts (both in `reports/interp_q1_tagger_repairs.md`); **Q3** how the restorer decides where to insert and what (`reports/interp_q3_restorer.md`); **Q4** how the two fine-tuned encoders differ from each other and from the pretrained BERT (`reports/interp_q4_compare_encoders.md`); **Q5** what fine-tuning added, with the frozen-BERT tagger as the control (this report).

**Q5 asks:** Q1–Q4 described what the fine-tuned tagger ended up with: it follows the labelling rules, reads their cues with late heads, and uses early heads to match copies. They could not say how much of that fine-tuning built and how much pretrained BERT already had. The frozen tagger has the same data, labels and inputs but an unchanged encoder, so it is the control. Concretely: (1) which rule factors does it follow (the pretrained last layer already encodes them) and which does it miss (fine-tuning added them); (2) are the heads that carry its cues the same heads the fine-tuned tagger uses (fine-tuning re-used pretrained heads) or different ones (it built new circuits); (3) is the effect in the same layers.

## Summary

Fine-tuning added most of what Q1 and Q2 found. The frozen tagger follows the rules for **none** of the three classes (agreement with the text rule 0.46, 0.53 and 0.51, against 0.81, 0.79 and 0.87 for the fine-tuned tagger). What it has:

* **A word-dependent form of repetition detection.** It tags a repeated function word (`the the` 1.00, `very very` 0.50) but rarely a repeated content word (`went went` 0.08), and it is disturbed by a filler between the copies, which the rule ignores and the fine-tuned tagger ignores (frozen: 0.60 to 0.41 when `uh` is inserted).
* **A partial-word effect.** A cut-off partial word after a run raises its repair-like tagging to about 0.5 whatever the overlap, while a filler cue (`uh`, `you know`) does nothing for two-word reparanda (0.04–0.17, against 1.00).
* **Almost no false start** (tag rates 0.00–0.08 for every fragment length), and almost no repair on natural text (recall 0.05 against 0.36 fine-tuned; false start 0.03 against 0.65).

At the head level, the pretrained encoder already contains the **early copy-matching heads** (L2H0 and L2H9 put 0.79 of the run's attention on the earlier copy) that also lead the fine-tuned tagger's list, but with a single ten-head set removing 0.84 of the frozen tagger's repetition recall against 0.31–0.43 for the fine-tuned tagger: fine-tuning kept those heads and spread the effect over many more. For repair and false start the frozen tagger does not tag the pairs, so its head results measure a sub-threshold signal; the strongest head there is L11H4, one of the four layer-11 heads of the fine-tuned tagger.

## Notebooks

| Notebook | Outputs |
|---|---|
| `notebooks/mech_interp_q5a_frozen_tagger_rules.ipynb` (the Q2 notebook on the frozen tagger) | `interp/interp_outputs_q5a/` |
| `notebooks/mech_interp_q5b_frozen_tagger_heads.ipynb` (the Q2b notebook on the frozen tagger) | `interp/interp_outputs_q5b/` |

The notebooks are the Q2 and Q2b notebooks with only the loader changed: `model.encoder` is the unmodified `bert-base-uncased` and `model.head` is the frozen tagger's classifier, so every test (rule grids, natural snippets, cue interventions, single-cue pairs, per-head patching, held-out ablation) is identical to the fine-tuned runs. The comparison tables below compare with `interp/interp_outputs_q2/` and `interp/interp_outputs_q2b/`; the head comparison (`interp/interp_outputs_q5b/frozen_vs_finetuned.csv`) was computed from the two saved `raw_effects.npz` files after the Colab run (the notebook's comparison cell is skipped when that file is not uploaded). The Q2 reference rule is the project's labelling rule; the rebuilt label counts match the project's stored counts exactly (see the Q3 report), so the assumption made in Q2 that the training labels came from that code is now checked.

## Findings

### 1. Rule following: the frozen tagger does not follow the rules (Q5a)

Agreement with the text-only rule on generated sentences (12 per condition):

| Family | Frozen | Fine-tuned (Q2) |
|---|---|---|
| A1 repetition | 0.46 | 0.81 |
| A2 repair grid | 0.53 | 0.79 |
| A3 false start | 0.51 | 0.87 |

Rate at which the target words are tagged (frozen, fine-tuned in brackets):

| Condition | Frozen | Fine-tuned |
|---|---|---|
| Exact copy, n = 1, 2, 3, 4 | 0.25, 0.33, 0.39, 0.25 | 1.00, 1.00, 0.94, 0.75 |
| Copy n = 2 with `uh`, `uh um`, `you know`, `i mean` between | 0.12, 0.33, 0.29, 0.12 | 1.00 each |
| Reduplication `the the`, `very very`, `went went` | 1.00, 0.50, 0.08 | 1.00 each |
| `bye bye`, `so so` (rule: not tagged) | 0.17, 0.33 | 0.00 |
| `night night`, `boom boom` (rule: not tagged; fine-tuned tags both) | 0.25, 0.58 | 1.00 |
| Near-copy (last word differs) with `uh` or `you know` cue (rule: repair) | 0.17, 0.04 | 1.00 each |
| Near-copy with a partial-word cue (rule: repair) | 0.58 | 0.96 |
| Exact copy plus a partial word, n = 2 (rule: repetition) | 0.54 | 1.00 |
| Near-copy, first word differs, partial-word cue (rule: not tagged) | 0.42 | 0.42 |
| False start, fragment length 2, 3, 4, 5 | 0.04, 0.03, 0.04, 0.00 | 1.00, 1.00, 0.90, 0.80 |
| False start, filler between the partial word and the restart | 0.00 | 0.89 |
| Partial word cut at the start (rule: not tagged) | 0.19 | 0.00 |

* Repetition detection is not a copy test: it depends on which word is repeated (function words are tagged, content words are not) and on a filler between the copies. Nothing in the frozen tagger's behaviour treats the rule's exceptions (`bye bye`, `so so`) as exceptions.
* Repair and false start in the frozen tagger are essentially absent. For two-word reparanda the tag rate with a filler cue is 0.04–0.17 against 1.00 (longer reparanda: 0.00–0.15 against 0.45–1.00). Where the frozen tagger does tag something near a repair or a false start, it is after a partial word, whatever the overlap pattern (0.42–0.67 across overlap conditions), which is the one cue it has.
* The fine-tuned tagger's strict, rule-like behaviour (Q2) is therefore not inherited from pretraining: filler tolerance, the need for a cue, the first-word match and the partial word plus clause starter were all added by fine-tuning.

Natural snippets (gold words recovered; the text rule recovers 0.85, 0.36 and 0.76):

| Class | Frozen tagger | Fine-tuned tagger | Frozen only | Rule only | Neither (frozen) |
|---|---|---|---|---|---|
| REPETITION | 0.58 [0.50, 0.66] | 0.81 | 0.02 | 0.30 | 0.13 |
| REPAIR | 0.05 [0.02, 0.09] | 0.36 | 0.03 | 0.34 | 0.61 |
| FALSE_START | 0.03 [0.00, 0.06] | 0.65 | 0.00 | 0.74 | 0.24 |

This agrees with the project's own frozen-tagging result (repetition 63.50, repair and false start near 4).

Cue interventions on natural runs (change in P(class) on the run's words, 95% interval; tag rate in the notes):

| Class | Intervention | Frozen | Fine-tuned (Q2) |
|---|---|---|---|
| REPETITION (P before 0.60 against 0.85) | insert `uh` between the copies | −0.19 [−0.24, −0.14] | −0.00 |
| | insert `dog` between the copies | −0.47 [−0.53, −0.40] | −0.81 |
| REPAIR (P before 0.12 against 0.38) | delete the cue words | −0.09 [−0.12, −0.05] | −0.37 |
| FALSE_START (P before 0.09 against 0.66) | delete the partial word | −0.08 [−0.12, −0.05] | −0.66 |
| | restart word → `dog` | −0.05 [−0.09, −0.02] | −0.63 |

For repair and false start, the frozen tagger's probabilities are too low before the intervention for the cue deletions to move them much; the interventions confirm there is little to remove. The repetition rows show the frozen tagger reacts to both an inserted `uh` (which the rule and the fine-tuned tagger ignore) and an inserted content word, less sharply than the fine-tuned tagger reacts to the latter.

### 2. Head level: early copy heads are inherited, the readout is not (Q5b)

**Pairs.** The Q2b single-cue pairs were rebuilt with the frozen tagger, keeping only pairs whose tag flips. Repetition gives 72 flipping pairs (fine-tuned: 106). Repair, false-start partial word and false-start restart word have fewer than 5 flipping pairs, so the notebook fell back to all candidates (46, 44, 41; fine-tuned: 17, 34, 33 flipping). In those cases the class-versus-`O` logit gap for the original sentence is negative (−2.7, −3.3, −3.3): the frozen tagger does not tag the runs, and the head effects below are shares of a sub-threshold gap, which is weaker evidence than a tag flip. The mean logit gap between original and changed sentence is much smaller in the frozen tagger (repetition 8.8 against 15.8; false-start partial word 3.2 against 12.9; restart word 0.6 against 9.7; repair 2.1 against 10.5).

**Repetition (genuine flips).** Top heads, noising effect at the run's words, attention from the run to the copy word:

| Head | Effect | Attention to the copy |
|---|---|---|
| L2H9 | 0.178 [0.15, 0.21] | 0.79 |
| L2H0 | 0.177 [0.14, 0.21] | 0.79 |
| L1H1 | 0.077 | 0.50 |
| L4H11 | 0.067 | 0.46 |
| L3H9 | 0.055 | 0.49 |
| L8H2, L6H6, L5H9, L7H2, L7H8 | 0.02–0.06 | 0.16–0.51 |

Fine-tuned top ten: L3H0, L8H8, L11H8, L5H0, L9H10, L2H6, L2H9, L2H0, L8H9, L5H9, each with effect at most 0.04. L2H0 and L2H9 are therefore the pretrained model's copy detectors and stay in the fine-tuned tagger's list, with the same attention to the copy (0.72), but with about a sixth of the effect each, because the load is shared with many more heads, including late readout heads (L8H8, L11H8, L9H10, L8H9). Spearman correlation of the 144 head effects is 0.50; the top-10 overlap is 3 of 10 (L2H0, L2H9, L5H9). The share of the summed head effect that lies in layers 0–5 is 0.67 in the frozen tagger and 0.41 in the fine-tuned tagger; in layers 10–11 it is 0.09 and 0.17.

**Repair and false start (sub-threshold).** The head that stands out is **L11H4**: false start partial word 0.213 [0.17, 0.27] with denoising 0.36 (attention to the partial word 0.17), restart word 0.143, repair 0.077; L11H8 follows (0.04, 0.11, 0.06). In the fine-tuned tagger L11H4 is one of the four layer-11 heads (L11H2, L11H3, L11H4, L11H8) that read the partial word (Q4c); L11H2, the strongest there, does not appear in the frozen top ten. Top-10 overlap with the fine-tuned head sets is 3 of 10 for both false-start cues (L7H8, L9H10, L11H4 for the partial word; L7H8, L11H4, L11H8 for the restart word) and 1 of 10 for repair (L11H8). Spearman correlations are 0.36, 0.03 and 0.43. The share of summed effect in layers 10–11 is larger in the frozen tagger for the false-start partial word (0.53 against 0.26) and for repair (0.26 against 0.13). These cue effects are an order of magnitude smaller in the logit gap than in the fine-tuned tagger, and they come from pairs the frozen tagger does not tag, so they show which heads move the class-versus-`O` logit, not which heads produce a tag.

**Held-out ablation** (recall drop on pairs from the second half of the snippets, 95% interval; random 10 = mean of 20 random sets). Repair and false-start recall is 0.04 and 0.00 before any ablation, so only repetition and the controls are informative:

| Heads ablated | REPETITION (recall 0.98) | FILLER_BACKCHANNEL (0.48) | FILLER_DM (0.65) | PARTIAL_WORD (1.00) | FILLER_HESITATION (1.00) |
|---|---|---|---|---|---|
| selected for repetition | **0.84** [0.71, 0.95] | 0.44 [0.31, 0.57] | 0.14 [0.06, 0.24] | **0.75** [0.65, 0.85] | 0.00 |
| selected for repair | 0.58 [0.42, 0.74] | 0.01 | 0.05 | 0.04 | 0.00 |
| selected for false start (either cue) | 0.00–0.05 | 0.00–0.01 | 0.02 | 0.00 | 0.00 |
| fine-tuned tagger's Q1d repetition heads | 0.19 [0.08, 0.30] | 0.00 | 0.00 | 0.00 | 0.00 |
| fine-tuned tagger's Q1d repair heads | 0.26 [0.14, 0.37] | 0.02 | 0.02 | 0.00 | 0.00 |
| fine-tuned tagger's Q1d false-start heads | 0.23 [0.12, 0.36] | 0.01 | 0.00 | 0.01 | 0.00 |
| fine-tuned tagger's Q1 template top-10 | 0.14 [0.05, 0.23] | 0.01 | −0.02 | 0.00 | 0.00 |
| random 10 | 0.04 [0.01, 0.08] | 0.00 | 0.00 | 0.00 | 0.00 |

* The frozen tagger's repetition detection collapses when the ten early heads selected for it are removed (0.98 to 0.14), against 0.31–0.43 for the three head sets of the fine-tuned tagger that were tested (Q1d, Q2b, Q1 template). The fine-tuned tagger's own sets remove 0.14–0.26 of the frozen tagger's repetition recall.
* The repetition-selected heads are **not specific** in the frozen tagger: the same ten heads also remove 0.75 of its partial-word recall and 0.44 of its backchannel recall, where in the fine-tuned tagger partial words and fillers stay within 0.01. This may be partly an input-shift effect of ablating early heads when the classifier was trained on unperturbed last-layer vectors; the random-head control (0.00–0.04) shows it is not just any ten heads.

### 3. How this fits the earlier findings

* The base encoder's fresh linear probes (Q4b) already lost the task information with depth (repetition 0.88 at layer 4 and 0.82 at layer 12; repair 0.81 at layer 6 and 0.68 at layer 12; false start 0.76 at layer 12, against 0.96, 0.93 and 0.98 for the fine-tuned tagger). A classifier on the last layer therefore has little to read for repair and false start, which is what the frozen tagger shows: its false start and repair are near zero, and its repetition is partial.
* The early copy-matching heads and a few late reading heads (L11H4, L11H8, L7H8, L9H10) exist in the pretrained model. What fine-tuning added is the later part: it kept the information through the top layers, made the cue-specific readout reliable (filler for repair, partial word plus starter for false start), made it word-independent and filler-tolerant for repetition, and made it redundant (many heads share each effect).

## Interpretation

1. **Pretraining supplies the matching machinery, fine-tuning builds the rule.** The copy-matching heads L2H0 and L2H9 attend to the earlier copy in the pretrained model, and they carry most of the frozen tagger's repetition tagging. The rule-specific behaviours (filler tolerance, cue requirements, false start) are absent in it.
2. **Fine-tuning turns a brittle circuit into a redundant one.** The frozen tagger loses 0.84 of repetition recall when ten heads are removed; the fine-tuned tagger loses 0.3–0.4 with its best sets, and the distributed pattern of Q1 (top-10 removing 0.63 of the effect) is a product of fine-tuning.
3. **The late cue-reading heads are partly inherited.** L11H4, L11H8, L7H8 and L9H10 appear in both models' lists, but in the frozen tagger the signal they carry is too weak to produce a tag. The tagger-specific top-layer circuit of Q4c (L11H2, L11H3, L11H4, L11H8) is therefore a combination of pretrained heads and fine-tuned changes, with L11H2 and L11H3 not visible in the frozen tagger's list.

## Limits

* **One frozen tagger, one fine-tuned tagger, one run each**, and the classifier heads differ (a one-hidden-layer MLP on the frozen encoder, a linear layer on the fine-tuned one), so differences also reflect the head and the training procedure, not only the encoder. The MLP is the more expressive head, which makes the frozen tagger's weakness more striking.
* **Repair and false-start head results are sub-threshold** (fewer than 5 flipping pairs; the frozen tagger does not tag these runs). They locate heads that move the class-versus-`O` logit, not heads behind a tag, and the held-out ablation cannot test them (recall 0.04 and 0.00 before ablation).
* **The classifier was trained on unperturbed last-layer vectors**, so head ablations also move its input off the training distribution; this may explain part of the non-specific drops (partial words, backchannels).
* **The pairs differ between the models** (each keeps only the pairs that flip), so head comparisons are between 144-number effect maps, not matched sentences.
* Generated conditions have 12 sentences each and no intervals; natural snippets are the 360 spot-check lines, which may have been seen in training; rule-derived labels.

## Suggested next steps

* **Layer-wise readout without training:** apply the frozen tagger's trained classifier, and the existing probes of Q4b, to the intermediate layers of both encoders, to see where the information that fine-tuning adds first becomes readable.
* **Graft fine-tuned heads into the base:** copy the fine-tuned L11H2, L11H3, L11H4, L11H8 (or the layer 7–9 heads) into the pretrained encoder and run the existing frozen classifier on it, to see which heads give a frozen tagger its repair and false-start ability (inference only; the classifier may be mismatched).
* **Layer swaps at inference:** replace the top 2, 4 or 6 layers of the base encoder by the fine-tuned ones and read the frozen classifier and the fine-tuned head on the result (no training).
* **Repair data for the frozen comparison:** an evaluation set where the frozen tagger tags enough repairs for pair patching to be a tag flip.
