# Mechanistic interpretability of the disfluency tagger and restorer

Models: `tagger/` and `restorer/` in `imradhe/cl2-disfluency-restoration-models`. Both are `bert-base-uncased` plus a linear head, fine-tuned with the same recipe for different jobs.

* The **tagger** labels each word of a verbatim transcript with one of 10 classes (head over the first word-piece of each word). Test F1: repair 52.8, false start 62.8.
* The **restorer** reads a cleaned transcript and, at each gap, predicts up to three insertions from about 330 classes (literals, copy pointers `=COPYk`, partial-word prefixes). Reported test results: gap F1 49.1, typed-word F1 16.4.

This report consolidates four detailed reports: `interp_q1_tagger_repairs.md` (Q1, Q2), `interp_q3_restorer.md` (Q3) and `interp_q4_compare_encoders.md` (Q4). Numbers below come from those; see them for tables, intervals and notebooks.

## Questions and answers in one view

| | Question | Answer |
|---|---|---|
| **Q1** | How does the tagger find repetitions, repairs and false starts? | It reads the words that come after. About ten mostly late-layer heads, working at the abandoned words, write "this word is abandoned" into them. The mechanism is distributed; no head is a bottleneck. |
| **Q2** | Does it implement the labelling rules or use shortcuts? | It implements them. Each class depends on its rule's cue, and deleting the cue removes the tag. Deviations are in rare cases and thresholds. |
| **Q3** | How does the restorer decide where to insert and what? | Where: from wide context, better than a lookup on the next word. What: rarely right. Whether to copy depends on the identity of the next word. A shared set of mid-layer heads does the work. |
| **Q4** | How do the two encoders differ from each other and from base BERT? | Small weight steps in nearly orthogonal directions; very different top layers; head-level solutions that do not transfer. |

## Q1. How the tagger finds repetitions, repairs and false starts

**It needs the whole exact copy and the words after it.** With restart "we went" after "we went", P(disfluent) at the first words is 0.997. Changing any one restart word drops it to 0.04 or less (other pronoun 0.008, other verb 0.012, different words 0.009). After a cut-off, one restart word is not enough (0.08); two are (0.997).

**Where the information moves.** Patching the residual stream at the restart words restores the effect in layers 0–1 and fades after layer 2. Patching at the abandoned words rises through layers 2–7 and reaches 0.99 at layer 7. The signal is written into the earlier words in the middle of the network; later layers read it.

**It is distributed.** Removing the top 1, 5, 10, 20 and 40 heads destroys 0.11, 0.47, 0.63, 0.84 and 0.96 of the effect; random heads of the same number destroy 0.00–0.19.

**The same heads matter on natural text, and only for the abandoned-word classes.** Ablating the ten template heads cuts recall of REPETITION by 0.35, REPAIR by 0.34 and FALSE_START by 0.45 (random 10 heads: 0.02–0.05). Fillers and partial words are untouched.

**Two head groups** (per-head patching on natural text and single-cue pairs):

* *Repair and false start* share a late-layer group (L7H8, L8H0, L9H10, L8H9, L11H2 and others) that, at the abandoned words, puts most attention on the cue itself: the filler for repair (L7H8: 0.95) and the partial word for false start (L11H2: 0.92). Heads chosen for repair remove repair and false start almost entirely (0.90–0.94 of recall).
* *Repetition* detects the copy with early-layer heads (L2H0, L2H6, L2H9, L3H0, L5H0; attention to the copy word 0.4–0.7) and shares only some late readout heads (L9H10, L8H9, L11H8) with the others. Ablating the false-start heads leaves repetition untouched.

## Q2. Rules or shortcuts

The labels come from text rules: repetition is an immediate copy of up to four words (fillers may sit between the copies); repair is a near-copy with a cue (filler or partial word); false start is two to four words before a cut-off partial word followed by a clause starter. On generated sentences the tagger agrees with the text-only rule at the abandoned words 0.81 (repetition), 0.79 (repair) and 0.87 (false start).

* Fillers between copies are tolerated (100% still tagged); a content word between copies kills the tag (0.85 to 0.06).
* Repair needs its cue: with no cue it is essentially never tagged (≤ 0.13); deleting the cue on natural runs drops P by 0.37 to zero.
* False start needs the partial word and the clause starter: deleting the partial word, completing it, or replacing the restart word with `dog` each drops P by 0.63–0.66; the matching controls move it by about 0.09.
* Deviations: it tags one-word fragments as false starts, applies a softer overlap threshold for repair, misses the rule's branch for long near-copies without a cue, and tags `night night` and `boom boom`, which the rule excludes.
* On natural gold words the tagger covers about what the text rule covers (recall 0.81/0.36/0.65 against 0.85/0.36/0.76). About half of the repair words are recovered by neither, so low repair recall comes mostly from information the text does not contain.

Per-head patching on single cues shows the readers: the late group attends directly to the filler and the partial word, while the clause starter gets almost no attention (≤ 0.02). The starter appears to reach the abandoned words through the partial word.

## Q3. How the restorer decides where and what

* **Where versus what.** At the default bias it gets gap F1 0.27 and typed F1 0.10 on my evaluation windows. Gap detection AUC is 0.79, against 0.70 for a lookup on the next word and 0.71 for left and right words. Of hesitation gaps, 0.35 get an insertion and 0.18 get the exact unit.
* **Gap detection uses wide context.** With only the next word kept, AUC is 0.67; ±2 words 0.77; ±5 0.79; full window 0.80. The left side alone (0.74) is slightly more informative than the right alone (0.71).
* **Whether to copy depends on the next word.** For repetition gaps, replacing the next word with another common word raises the pointer rate (0.155 to 0.245); a nonce word drives it to zero. The pointer is never chosen for a novel word, so the decision to repeat is made from the word's identity before anything is copied.
* **Heads.** Mid-layer heads (L6H11, L7H4, L7H0, L6H3, L8H11; L9H6 and L8H1 for repetition) matter across hesitation, discourse marker, backchannel and repetition. Removing the top 20 takes away most of the recall for hesitations (drop 0.11) and repetitions (0.13); random 20 heads change nothing (≈ 0.01). No single head matters much (largest 0.21 in log-probability).
* **Different heads from the tagger:** 0–1 of each insertion type's top ten heads is among the tagger's top ten.

## Q4. How the two encoders differ

**Weights.** Relative change of the encoder is 2.7% (tagger) and 3.2% (restorer). The cosine between the two models' weight changes is 0.07–0.10 per layer: nearly orthogonal. Only the layer norms show a small shared component (0.2–0.34).

**Representations.** Linear CKA at the last layer is 0.34 (base vs tagger), 0.43 (base vs restorer) and 0.24 (tagger vs restorer). The two fine-tuned models are less similar to each other than to the base at every layer from 4 up.

**Attention.** Layers 10–11 were reorganised most in both models, and partly in the same heads (L10H6, L10H9, L10H10, L10H11 are on both lists). These are not the heads found important in Q1 or Q3.

**Change marks the working heads.** Weight change identifies each model's own important heads even after matching layers (tagger p = 0.0006, restorer p = 0.007) and not the other model's.

**No transfer.** Ablating the other model's top-10 heads does what random heads do, with one exception: the restorer's heads reduce the tagger's repair recall by 0.15 (random: 0.02).

**The top layers.**

* The task information is linearly available from layers 6–9 in both models, and the top layers add little. Replacing layers 10–11 by the base's or the other model's changes probe AUC by at most 0.03.
* For the restorer, layers 10–11 heads are not needed.
* For the tagger, false start uses them: ablating all 24 heads costs 0.46 recall, as much as removing its own important heads (0.45). Putting the restorer's layers in costs 0.45 of false-start recall (0.65 to 0.20); putting the base's layers in costs about 0.09 (0.65 to 0.56).
* The cue computation is carried by four layer-11 heads (L11H2, L11H3, L11H4, L11H8) that read the partial word. Together they destroy about 0.20–0.26 and restore about 0.42 of the false-start cue effect, about five times four random heads of the same layers. Layer 10 contributes about as much as random heads.
* Swapping those four heads alone reproduces only about 16% of the loss from the restorer's layers; putting them back recovers 36% (random four: 13%); putting back all 24 attention heads recovers 84%.
* Layer 10 has little input-specific function and no format-only role (ablation 0.08, swap 0.07; interaction with layer 11 +0.01 [−0.05, 0.06]). The large loss of the restorer's complete layers (0.45) comes from its attention and its non-attention parts acting together (attention alone costs 0.19).

## What this says about the two models

1. **Two separate solutions on one pretrained network.** The tagger builds an abandoned-word signal from early copy matching and late cue reading. The restorer builds an insertion signal from shared mid-layer heads. The weights moved in orthogonal directions, the important heads are disjoint, and ablations do not transfer.
2. **The tagger implements its labelling rules.** The same cue that defines each class in the rules is what the late heads read, and it can be removed to remove the tag.
3. **The restorer is a lexical-prior model with wide context.** It knows where fillers tend to occur and whether the next word invites a repeat, but rarely which filler.
4. **The top layers are partly task-specific for the tagger.** Task information is in place by layers 6–9; the tagger's top layers add a small circuit of cooperating heads for the cue-reading classes, and the restorer's top layers do not.

## Scope of the evidence

The detailed reports list the limits per question. Two bear directly on how to read this report and are kept here on purpose.

* **Q3 absolute scores are not comparable to the project's.** My restorer evaluation windows have no utterance boundaries, which the model was trained with, so the 0.27 gap F1 and 0.10 typed F1 are well below the reported 0.49 and 0.16. The comparisons within Q3 (restorer against lookup, context masking, head ablation against random heads) are the findings to rely on; the backchannel results are the least reliable, and repair and false-start insertion could not be evaluated.
* **Repair rests on few cases:** 17 flipping pairs in the head-level work, about 8 in the held-out half.

Also: one training run per model, snippets that may have been seen in training, and rule-derived labels.

## Notebooks

| Question | Notebooks (in `notebooks/`) | Outputs (in `interp/`) |
|---|---|---|
| Q1 | `mech_interp_tagger_repairs`, `…_q1b_natural_repairs`, `…_q1c_filler_control_ci`, `…_q1d_per_head_natural` | `q1_interp_outputs`, `interp_outputs_q1b`, `_q1c`, `_q1d` |
| Q2 | `mech_interp_tagger_q2_rules_vs_shortcuts`, `…_q2b_cue_patching` | `interp_outputs_q2`, `_q2b` |
| Q3 | `mech_interp_restorer_q3` | `interp_outputs_q3` |
| Q4 | `mech_interp_q4_compare_encoders`, `q4b_top_layers`, `q4c_top_layer_heads`, `q4d_swap_layer11_heads`, `q4e_layer10_function_vs_compat` | `interp_outputs_q4`, `_q4b`, `_q4c`, `_q4d`, `_q4e` |

## Open follow-ups

* Re-run Q3 with real utterance boundaries (needs the Switchboard transcripts, which are no longer on this machine).
* Test the starter relay by patching at the partial word.
* Swap the feed-forward and layer-norm parts of layers 10–11 directly, and repeat the swaps with a logit-gap measure.
* Why the restorer's heads reduce the tagger's repair recall.
* More repair data, and replication over seeds.
