# Interpretability of the tagger, Questions 1 and 2: how does it find repetitions, repairs and false starts, and which heads read which cue?

Model: `tagger/` in `imradhe/cl2-disfluency-restoration-models`: `bert-base-uncased` plus one linear head over the first word-piece of each word, 10 classes. Test-set F1 for repair is 52.8 and for false start 62.8, against 1.7 and 1.1 for the linear model on the same features.

## Research questions

The study is a mechanistic interpretability analysis of the two models in the repository, the **tagger** and the **restorer**. It has four questions; this report covers the first two.

* **Q1. How does the tagger find repetitions, repairs and false starts?** What information it uses (in particular, whether it needs the words after the abandoned stretch), in which layers that information appears, and which attention heads carry it. Findings 1–5 and 7, from the template notebooks (Q1, Q1b, Q1c, Q1d) and the single-cue patching (Q2b).
* **Q2. Does the tagger implement the labelling rules, or does it use shortcuts?** The repetition, repair and false-start labels are produced by explicit text rules; the question is which parts of those rules the tagger follows exactly, which it approximates, and whether it adds cues of its own. Finding 6, from the rule grids and interventions (Q2).
* **Q3. How does the restorer decide where to insert and what to insert?** Gap detection against word choice and the role of the copy pointers. Separate report: `reports/interp_q3_restorer.md`.
* **Q4. How do the two fine-tuned encoders differ from each other and from the pretrained BERT they started from?** Weights, representations and attention heads. Separate report: `reports/interp_q4_compare_encoders.md`.

## Summary

The tagger needs the words **after** a reparandum to tag it. For repetitions, repairs and false starts, it relies on a **distributed set of about ten attention heads**, mostly in layers 7–11, that act at the earlier words. Removing those heads removes the tag, while fillers and partial words are unaffected.

The labels come from explicit text rules, and the tagger follows those rules closely (Finding 6, Q2). The cue each rule depends on is also what the tagger needs: a copy for repetition, a filler plus a partly matching restart for repair, and a cut-off partial word plus a clause starter for false start. Deleting that cue removes the tag.

Per-head patching on these single-cue changes (Finding 7, Q2b) shows two head groups:

* **Repair and false start share a late-layer group** (L7H8, L8H0, L9H10, L8H9, L11H2 and others) whose heads, at the reparandum words, put most of their attention on the cue word itself: the filler for repair (L7H8: 95%) and the partial word for false start (L11H2: 92%). The two false-start cues (partial word, restart word) use the same heads (top-10 overlap 8 of 10, identical ablation effects). The clause starter gets almost no direct attention (≤ 0.02), so it appears to reach the reparandum through the partial word. That last step is inferred from the attention numbers, not tested.
* **Repetition detects the copy with early-layer heads** (L2H0, L2H6, L2H9, L3H0, L5H0; attention to the copy word 0.4–0.7) and shares only some late readout heads (L9H10, L8H9, L11H8) with the other classes. Ablating the false-start heads leaves repetition untouched.

Whether each cue is read by the heads in the way these numbers suggest is therefore supported at the head level for repair and false start. The evidence for repetition rests on the early-layer attention and the Q1/Q1b results. The repair evidence is thin (17 pairs, about 8 in the held-out half).

The tagger deviates from the rules only in rare cases: it tags one-word fragments, applies a softer overlap threshold for repair, and does not implement the rule's branch for long near-copies without a cue.

## Question and hypothesis

Reparandum labels (REPETITION, REPAIR, FALSE_START) are put on the abandoned words, and what makes them abandoned comes after. A word at position *i* can therefore only be tagged by looking right. The hypothesis was that attention heads let reparandum words find their restart, and the head reads that out. Q2 later showed that "restart" means different things for the three classes, because each has its own labelling rule (see Finding 6).

Notebooks (all self-contained, run on Colab; outputs in `interp/`):

| Part | Notebook | Outputs |
|---|---|---|
| Q1 | `notebooks/mech_interp_tagger_repairs.ipynb` | `interp/q1_interp_outputs/` |
| Q1b | `notebooks/mech_interp_tagger_q1b_natural_repairs.ipynb` | `interp/interp_outputs_q1b/` |
| Q1c | `notebooks/mech_interp_tagger_q1c_filler_control_ci.ipynb` | `interp/interp_outputs_q1c/` |
| Q1d | `notebooks/mech_interp_tagger_q1d_per_head_natural.ipynb` | `interp/interp_outputs_q1d/` |
| Q2 | `notebooks/mech_interp_tagger_q2_rules_vs_shortcuts.ipynb` | `interp/interp_outputs_q2/` |
| Q2b | `notebooks/mech_interp_tagger_q2b_cue_patching.ipynb` | `interp/interp_outputs_q2b/` |

## Methods in brief

* **Templated minimal pairs (Q1, Q1b).** Ten-token sentences `P R1 R2 S1 S2 T1 T2 T3` where only the restart `S` changes: exact copy, one word shared, nothing shared; later, three-word reparanda with graded partial copies and an editing term ("i mean"). 300 sentences per condition, all words single word-pieces.
* **Residual-stream and per-head activation patching** (noising and denoising), plus cumulative ablation against a random-head control.
* **Natural text (Q1b–Q1d).** The project's spot-check snippets: 360 unique lines, 40 per class file, with gold tags. Heads are mean-ablated (replaced by their average output). Intervals are 95% bootstrap over snippets.
* **Counterfactual pairs on natural text (Q1d).** The words after a gold run are replaced by random words with the same number of word-pieces; only pairs that really flip the tag are used. Heads are chosen on one half of the snippets and tested on the other.
* **Rule grids and interventions (Q2).** The text-only part of the project's labelling rules (`src/swb/label.py` in `old_code_backup_2026-11-20.tar.gz`; I assume the training labels came from this version) was re-implemented as a reference. About 3,000 generated sentences vary one factor at a time (12 per condition), and natural runs are edited one element at a time (remove the cue, the partial word, the restart word, or insert a word between copies).
* **Single-cue patching (Q2b).** One word per pair is replaced by another word with the same number of word-pieces: the first word of the copy (repetition), the filler or partial word after the run (repair; `uh`/`um` becomes `yeah`), the partial word, or the clause starter (false start). Only pairs that flip the tag are used. Per-head noising and denoising patches at the run's words and at the changed word, attention from the run to the changed word, and a held-out test: heads chosen per cue on one half of the snippets, ablated on the other.

## Findings

### 1. The tagger needs the whole copy, and then fires almost certainly (Q1, Q1b)

| Restart after "we went" | P(disfluent) at the first words |
|---|---|
| copy ("we went") | 0.997 (always REPETITION) |
| same pronoun, other verb | 0.012 |
| other pronoun, same verb | 0.008 |
| different words | 0.009 |

With three-word reparanda, changing **any one** of the three restart words drops the tag to 0.04 or less. After a cut, one restart word is not enough (0.08); two are (0.997). An editing term between the two copies barely matters: with "i mean" inserted, 91% of sentences are still tagged, as REPETITION and not REPAIR; "i mean" followed by different words is never tagged. No templated variant in Q1 or Q1b produced REPAIR. Q2 explains why: the repair rule needs a cue (a filler or a partial word) in addition to the near-copy, and those templates had none.

### 2. The information moves from the restart to the reparandum between layers 2 and 7 (Q1)

Patching the residual stream at the restart words restores the whole effect in layers 0–1 and fades after layer 2. Patching the reparandum words rises through layers 2–7 and reaches 0.99 at layer 7. The "a copy follows" signal is therefore written into the earlier words in the middle of the network, and the later layers only read it.

### 3. It is distributed (Q1)

| Heads removed | Share of the effect destroyed (top heads) | Random heads of the same number |
|---|---|---|
| 1 | 0.11 | 0.00 |
| 5 | 0.47 | 0.05 |
| 10 | 0.63 | 0.04 |
| 20 | 0.84 | 0.07 |
| 40 | 0.96 | 0.19 |

The three heads with the strongest copy-attention (L3H0, L2H6, L1H11) each have a small causal effect on their own, which suggests redundancy.

### 4. The same heads matter on natural text, and only for the reparandum classes (Q1b, Q1c)

Share of gold words still recovered, all snippets (95% interval for the drop in brackets for the ten Q1 heads):

| Class | No ablation | Drop, Q1 top-10 | Drop, 10 random heads |
|---|---|---|---|
| REPETITION | 0.81 | 0.35 [0.26, 0.44] | 0.02 |
| REPAIR | 0.36 | 0.34 [0.21, 0.47] | 0.02 |
| FALSE_START | 0.65 | 0.45 [0.35, 0.55] | 0.05 |
| FILLER_HESITATION | 1.00 | 0.00 | 0.00 |
| PARTIAL_WORD | 1.00 | 0.00 | 0.00 |
| FILLER_DM | 0.75 | 0.00 | 0.00 |
| FILLER_BACKCHANNEL | 0.50 | 0.01 [0.00, 0.03] | 0.00 |

The ablation is not a general breakage: fillers and partial words are untouched, and the rate at which ordinary words are tagged as disfluent does not rise; it falls slightly (about 0.02 before, 0.01 after), so the model becomes more conservative rather than noisier.

Not every right-context-dependent class is affected: discourse-marker fillers depend on right context as strongly as repair (a drop in P of 0.32 when the following words are cut, against 0.34) and are untouched. The heads therefore serve the reparandum classes specifically, not right-context reading in general. Natural-text right-context curves: repetition is tagged once two following words are seen, repair needs three to five, false start two to five.

### 5. Per-head search on natural text finds nearly the same heads (Q1d)

113 repetition, 19 repair and 35 false-start pairs. Single-head effects are small (largest 0.14, L7H8 for repair), and most of the strongest heads act at the run's own words in layers 7–11. Of each class's natural top ten, 7 (repetition), 8 (repair) and 5 (false start) are among the 15 template heads. L9H10 and L8H9 are in all three classes' top ten. A few late-layer heads (L8H0, L8H8, L11H2, L11H3) were not in the template list.

Held-out test: the ten heads with the largest effect on one half of the snippets were ablated on the other half (recall drop, 95% interval):

| Heads ablated | REPETITION | REPAIR | FALSE_START |
|---|---|---|---|
| selected for REPETITION | 0.30 [0.18, 0.43] | 0.68 | 0.19 |
| selected for REPAIR | 0.42 | 0.94 [0.80, 1.00] | 0.86 |
| selected for FALSE_START | 0.06 [0.02, 0.11] | 0.74 | 0.92 [0.86, 0.98] |
| Q1 template top-10 | 0.43 | 0.90 | 0.64 |
| random 10 | 0.02 | 0.07 | 0.07 |

Fillers and partial words stay at zero drop in every row.

* Repair and false start are fragile and depend on nearly the same heads (each set removes about 0.7–0.9 of the other class).
* Repetition is more robust: its own best heads remove only 30%, and the false-start heads hardly touch it.
* For false start the natural search beats the template heads (0.92 against 0.64, intervals do not overlap); for repair the two are tied.

### 6. The tagger follows the labelling rules, and each class depends on its rule's cue (Q2)

The labels are produced by text rules. In short: REPETITION is an immediate copy of up to four words (fillers may sit between the copies; `bye bye`, `night night`, `so so`, `boom boom` are excluded). REPAIR is a near-copy whose first word matches, needing at least half the words to match, plus a cue (a filler between the parts or a partial word at the end of the reparandum), or, with five or more words, at least 80% match without a cue. FALSE_START is two to four words before a cut-off partial word (`wha-`) that the next word does not complete, when the next word is a clause starter.

**Generated sentences** (12 per condition; agreement with the text-only rule at the reparandum words: 0.81 repetition, 0.79 repair, 0.87 false start):

| Rule factor | Tagger |
|---|---|
| Copies of 1–4 words | tagged (the 4-word case 75%) |
| Fillers between the copies (`uh`, `uh um`, `you know`, `i mean`) | still tagged (100%) |
| One to three content words between the copies | not tagged |
| `bye bye`, `so so` | not tagged, as the rule says |
| `night night`, `boom boom` | tagged (rule: not): the rare exceptions are not learned |
| False start: 2–4 words, partial word, clause starter | tagged |
| False start: no partial word, partial word cut at the start, restart word not a clause starter, next word completes the partial | not tagged |
| Repair, no cue (up to four words) | essentially never tagged (≤ 0.13) |
| Repair, filler cue (`uh`, `you know`) | tagged (mean 0.46–0.48; rule 0.58) |
| Repair, first word differs | not tagged, as the rule says |

**Deviations.** The tagger tags one-word fragments as false starts (100%; the rule needs two words or more); with a filler cue it also labels near-copies with only one of three words matching (0.4–0.5; the rule needs half); its partial-word cue for repair is weaker (0.23 against 0.42); and it does not implement the rule's branch for long near-copies without a cue (0.00–0.13 against 1.0). Exact copies of five or six words are left untagged by the tagger, whereas my re-implementation of the rule labels all but the first word as REPAIR through a shifted near-copy match, which looks like a quirk of the rule.

**Natural runs, one element changed** (change in P(class) on the run's words, 95% interval over runs):

| Class | Intervention | Runs | Change | Still tagged after |
|---|---|---|---|---|
| REPETITION | insert `uh` between the copies | 140 | −0.00 [−0.02, +0.01] | 0.85 (before 0.85) |
| REPETITION | insert `dog` between the copies | 140 | −0.81 [−0.86, −0.75] | 0.06 |
| REPAIR | delete the cue words (fillers, partial word) | 46 | −0.37 [−0.47, −0.27] | 0.00 (before 0.37) |
| REPAIR | control: delete the last word | 52 | −0.07 [−0.13, −0.02] | 0.27 |
| FALSE_START | delete the partial word | 44 | −0.66 [−0.74, −0.57] | 0.00 (before 0.84) |
| FALSE_START | complete the partial word | 44 | −0.66 [−0.75, −0.57] | 0.00 |
| FALSE_START | restart word → `dog` | 42 | −0.63 [−0.71, −0.53] | 0.07 |
| FALSE_START | control: last word → `dog` | 53 | −0.09 [−0.16, −0.04] | 0.58 |

**Coverage on natural gold words**, against the text-only rule:

| Class | Rule recall | Tagger recall | Both | Tagger only | Rule only | Neither |
|---|---|---|---|---|---|---|
| REPETITION | 0.85 | 0.81 | 0.81 | 0.00 | 0.05 | 0.15 |
| REPAIR | 0.36 | 0.36 | 0.23 | 0.13 | 0.13 | 0.51 |
| FALSE_START | 0.76 | 0.65 | 0.56 | 0.09 | 0.20 | 0.15 |

The tagger covers about what the text rule covers. For repair, half of the gold words are recovered by neither, which suggests that low repair recall comes mostly from information the text does not contain (pauses and the original rule's timing cues). The tagger finds 9–13% of repair and false-start gold words that my text-only rule does not, which is the only sign of cues beyond the rule.

### 7. Which heads read which cue (Q2b)

Pairs that flip: 106 repetition (copy broken), 17 repair (cue replaced), 34 false start (partial word replaced), 33 false start (restart word replaced); about half of each in the held-out half.

**Where the heads look.** Top heads per cue, with the attention the run's words put on the changed word in the original sentence:

| Cue | Heads (noising effect, attention run → cue) |
|---|---|
| Repair filler | L7H8 (0.19, 0.95), L8H0 (0.09, 0.58), L9H10 (0.08, 0.18), L8H9 (0.07, 0.30), L7H2 (0.06, 0.48) |
| False start, partial word | L11H2 (0.07, 0.92), L9H10 (0.07, 0.80), L7H8 (0.07, 0.82), L8H9 (0.06, 0.59), L8H0 (0.05, 0.52), L11H4 (0.03, 0.88) |
| False start, restart word | L11H2 (0.09, 0.00), L7H8 (0.08, 0.02), L8H0 (0.05, 0.01), L9H10 (0.05, 0.00), L8H9 (0.05, 0.02) |
| Repetition, copy word | L3H0 (0.04, 0.40; acts at the cue word), L8H8 (0.04, 0.02), L11H8 (0.04, 0.01), L5H0 (0.04, 0.61), L2H6 (0.03, 0.58), L2H9 (0.03, 0.72), L2H0 (0.03, 0.72) |

Single-head effects are small (largest 0.19, L7H8 for repair), as before. For repair and false start the strongest heads act at the run's words and attend heavily to the cue. For the restart word the same heads do not attend to it directly. For repetition, the early-layer heads attend strongly to the copy word, and the late heads (L8H8, L11H8, L9H10, L8H9) do not.

**Same heads for different cues?**

| Top-10 overlap (of 10) | repetition | repair | partial word | restart word |
|---|---|---|---|---|
| repetition | – | 3 | 2 | 3 |
| repair | 3 | – | 6 | 6 |
| false start, partial word | 2 | 6 | – | 8 |

Rank correlation of all 144 head effects: repetition–repair 0.67, repetition–partial word 0.48, repetition–restart word 0.28, repair–partial word 0.55, partial word–restart word 0.60. The top-10 of each cue overlaps 8 of 10 with the Q1d set of the same class (found by scrambling), so the Q1d heads were essentially these cue heads.

**Held-out ablation** (recall drop; ORIG pairs from the second half of the snippets; fillers, partial words and false alarms stay within 0.01 of zero in every row):

| Heads ablated | repetition | repair | false start, partial word | false start, restart word |
|---|---|---|---|---|
| selected for repetition | 0.41 | 0.50 | 0.39 | 0.42 |
| selected for repair | 0.16 | 0.90 | 0.92 | 0.91 |
| selected for false start, partial word | 0.00 | 0.70 | 0.92 | 0.91 |
| Q1d scrambling heads (same class) | 0.31 | 0.90 | 0.92 | 0.91 |
| Q1 template top-10 | 0.43 | 0.85 | 0.64 | 0.67 |
| random 10 | 0.02 | 0.04 | 0.07 | 0.07 |

* The heads selected for repair remove repair and both false-start cues entirely, and hurt repetition only a little. The false-start heads remove false start and most of repair but leave repetition untouched.
* The repetition-selected set hurts every condition, probably because it contains the shared late heads (L9H10, L8H9, L11H8).
* The per-cue sets do no better than the Q1d sets for repair and false start, so the cue-level view sharpens the description but does not find stronger heads. Intervals for the repair column are wide (about 8 test pairs).

## Interpretation

1. **Mechanism.** A group of mostly late-layer heads, acting at the reparandum words, reads the cue word and writes "this word is abandoned" into the reparandum. No single head is a bottleneck.
2. **Two parts, not one.** Repair and false start share a late-layer reading group: the heads put most of their attention on the filler or partial word, and the same heads serve both false-start cues. Repetition is different: early-layer heads (L2H0, L2H6, L2H9, L3H0, L5H0) match the copy, and it shares only some late readout heads (L9H10, L8H9, L11H8) with the other classes. This replaces the earlier reading that one group serves all three.
3. **Not just copy detection, but the rule's cues.** In natural text the Q1 heads attend more to later repeats of the same word only for repetition (L5H0, L7H1, L7H8), partly for repair (L4H3, L5H5), and not for false start, yet ablating them breaks all three. Q2 identified what the other classes need: a cut-off partial word followed by a clause starter for false start (which explains the false-start right-context curve rising only after two following words, and why scrambling the next five words destroyed the tag), and a filler or partial word plus a partly matching restart for repair. Q2b shows the late heads attend directly to the partial word and the filler. The clause starter is not attended directly, so it probably reaches the reparandum through the partial word; that is inferred, not tested.
4. **Structure, not a shortcut, for the main factors.** Adjacency, filler tolerance, first-word match, the need for a cue, and partial word plus clause starter are all followed. The deviations listed in Finding 6 are in rare cases or in thresholds. They are approximations of the rule, not evidence of a different strategy.

## Limits

* **Small, selected samples.** The spot-check files were drawn per class, 40 lines each. The repair counts are the weakest: 52 snippets in Q1c and only 19 counterfactual pairs in Q1d (about nine in the test half), so the repair intervals in Q1d are unreliable. Those 19 pairs are repairs the tagger already detects from the following words.
* **Training overlap.** The snippets may overlap the training data. No held-out test-set sentences were used.
* **Labels are rule-derived** for repetition, repair and false start, so a circuit that reproduces the labelling rule is not evidence of agreement with human annotation.
* **One model, one training run.** The bootstrap covers sampling error only.
* **Mean-ablation and single-head ranking.** Heads that matter only jointly can be missed, and mean-ablation depends on the stimulus set used for the means.
* **Counterfactuals are narrow.** Scrambling the next five words with same-length random words tests dependence on their identity, not on position or syntax, and can produce odd sentences.
* **Partial words** are written as `wha-`, which is an assumption about the model's input form.
* **Q2 reference rule.** The text-only rule is my re-implementation. It ignores pauses and utterance boundaries (so it over-extends false-start runs) and treats `you know` / `i mean` as discourse markers whenever they are adjacent. The labelling code was later recovered from the project backup: rebuilding the labels from the Switchboard transcripts with it reproduces the project's label counts exactly (3,131,723 tokens, all 11 labels), so the training labels come from that code. My text-only rule is still a re-implementation, and it differs from the labelling code in the points above (pauses, utterance boundaries).
* **Q2 grids and edits.** Each generated condition has 12 sentences and no intervals. Insertions such as `dog` are artificial. The control edits moved the tag a little (−0.07 and −0.09), so changes of that size are not specific to the cue. The false-alarm breakdown from Q2 was not saved and is not reported here.
* **Q2b pairs.** Only 17 repair pairs flip, so the repair rows rest on about 8 test pairs. Replacing `uh` with `yeah` leaves a word between the reparandum and the restart, so the repair effect is partly confounded with a gap. Only pairs where the cue matters are used. Attention shows where heads look; the causal evidence is the patching and ablation, which is at the level of head sets. Whether the clause starter reaches the run through the partial word was not tested.
* **Not tested.** Whether the partial word's representation carries the starter (position-specific patching at the partial word); whether the circuit differs for repairs with different surface forms; the restorer (see `reports/interp_q3_restorer.md`); and how these heads change in a differently trained model. The frozen-BERT control is now done (Q5, `reports/interp_q5_frozen_tagger.md`): the frozen tagger does not follow the rules of any of the three classes, and the early copy heads of this report (L2H0, L2H9) are already in the pretrained encoder, so fine-tuning added the rule-following and the late cue readers, not the copy matching.

## Suggested next steps

* **Test how the clause starter reaches the run.** Patch at the partial word's position (the heads that read it do so at that word), and check whether swapping the starter changes the partial word's representation in the layers below the late heads.
* **More repair pairs.** Run the cue patching on the real test split; 17 flipping pairs are too few for the repair claims.
* Greedy joint search for head sets, because single-head ranking underrates redundant heads.
* Repeat the held-out comparison on the real test split, where more repairs are available than in the spot-check files.
* Examine the tagger-only recoveries in Q2 (repair and false-start words the rule misses) to see which cues they use.
* The restorer (Question 3).
