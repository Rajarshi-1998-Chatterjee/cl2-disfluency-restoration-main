# Interpretability, Question 3 (timing restorers): what do the frozen-BERT restorers with timing inputs use, and is the pause a leak?

Models: `timing_restorer/text`, `timing_restorer/duration` and `timing_restorer/pause` in `imradhe/cl2-disfluency-restoration-models`. Each is a small classifier (LayerNorm on two vectors, Linear, GELU, Dropout, Linear) on the **frozen** `bert-base-uncased`. For a gap it reads the BERT vector of the word before it and of the word after it, an utterance-start flag and, for `duration`, six duration numbers (log duration and duration relative to the word's usual length, for both neighbouring words) and, for `pause`, three more about the time between the two words. The project's own note says the pause set is optimistic, because a removed word leaves its time between its neighbours.

Notebook: `notebooks/mech_interp_restorer_q3c_timing.ipynb`; outputs: `interp/interp_outputs_q3c_timing/`. Data: all 2,952 test windows (`interp/restorer_eval_test.jsonl.gz`), 114,082 gaps. Biases are each classifier's stored bias (text 3.0, duration 2.5, pause 1.5).

## Summary

* **The reproduction is exact.** Gap F1 / typed F1 are 0.427 / 0.149 (text), 0.485 / 0.179 (duration) and 0.737 / 0.303 (pause), equal to the project's results. The timing features rebuilt in the notebook are therefore the ones the models were trained on.
* **The pause restorer is a pause detector.** Replacing the pause inputs by their mean or by other gaps' values takes its gap F1 from 0.737 to 0.00–0.09 and its AUC from 0.981 to 0.67–0.74, below the text-only restorer's 0.864. Replacing both BERT vectors changes its AUC by only 0.01. The log pause alone has AUC 0.97–0.98 for every insertion type, higher than the fine-tuned restorer's AUC inside utterances. The result is not evidence of language knowledge.
* **The cue is an alignment artifact, and it is close to deterministic.** Outside utterance starts, 90% of gaps have no time between the two kept words and an insertion rate of 0.5%; the other 10% have a time gap and an insertion rate of 52%. The pause is therefore a near-indicator of "a word was removed here", whatever its type.
* **Durations are a modest, genuine cue.** The duration restorer improves the text restorer's gap F1 from 0.427 to 0.485 and its AUC from 0.864 to 0.894. The cue is mostly the duration of the word before the gap (alone: AUC 0.79 for hesitations; the relative duration 0.87), which fits a lengthened word before a filler; the duration of the word after is uninformative (AUC about 0.5).
* **What gets inserted improves only where the pause helps indirectly**: the pause model gets the right type for backchannels 0.63 and repetitions 0.48 (text and duration: 0.06 and 0.00; 0.10 and 0.00), still below the fine-tuned restorer for hesitations (0.24 against 0.38). Repair and false start: right type 0.06 and 0.03 even with the pause.
* **The decision to copy depends on the word after the gap** in all three, as in the fine-tuned restorer, and the pause model decides *whether* to insert from the pause and *what* from the words.

## Findings

### 1. Reproduction and types (Part A)

| Variant | Gap F1 | Typed F1 | AUC (where) |
|---|---|---|---|
| text | 0.427 | 0.149 | 0.864 |
| duration | 0.485 | 0.179 | 0.894 |
| pause | 0.737 | 0.303 | 0.981 |

Share of gold gaps where something is inserted (right type in slot 1 in brackets):

| Gold type | Gaps | text | duration | pause |
|---|---|---|---|---|
| hesitation | 3,543 | 0.72 (0.02) | 0.79 (0.04) | 0.84 (0.24) |
| discourse marker | 2,369 | 0.78 (0.01) | 0.75 (0.01) | 0.83 (0.14) |
| backchannel | 1,266 | 0.99 (0.06) | 0.98 (0.10) | 0.94 (0.63) |
| repetition | 2,528 | 0.51 (0.00) | 0.54 (0.00) | 0.89 (0.48) |
| repair | 219 | 0.61 (0.00) | 0.55 (0.00) | 0.96 (0.06) |
| false start | 91 | 0.71 (0.00) | 0.64 (0.00) | 0.92 (0.03) |
| no insertion | 103,451 | 0.16 | 0.13 | 0.05 |

The text and duration models insert at most gold gaps but almost never with the right type: they say "something here" and pick a hesitation or similar. The pause restorer has the right type much more often and adds only 0.05 false insertions.

### 2. Input attribution (Part B)

Change in gap-detection AUC when an input group is replaced (mean of all gaps / values of another random gap). F1 at a fixed bias is shown in the CSV but moves with the shift of the scores when an input is replaced, so the AUC is the cleaner measure.

| Input replaced | text | duration | pause |
|---|---|---|---|
| vector before the gap | −0.025 / −0.091 | −0.020 / −0.054 | −0.004 / −0.004 |
| vector after the gap | −0.045 / −0.092 | −0.038 / −0.071 | −0.005 / −0.006 |
| both vectors | −0.162 / −0.279 | −0.066 / −0.193 | −0.009 / −0.011 |
| utterance flag | −0.002 / −0.007 | −0.004 / −0.011 | 0.000 / 0.000 |
| duration, word after | – | −0.006 / −0.010 | 0.000 / 0.000 |
| duration, word before | – | −0.026 / −0.050 | −0.003 / −0.005 |
| pause | – | – | **−0.242 / −0.310** |
| all timing | – | −0.036 / −0.064 | −0.283 / −0.348 |

* **Text.** Both vectors carry the where; neither alone is decisive. The utterance flag does nothing for the where: the text-only classifier gets the utterance start from the `[SEP]` inside BERT, as the fine-tuned restorer does.
* **Duration.** Both vectors still matter (−0.19 when shuffled), the duration of the word before the gap matters more than that of the word after (−0.05 against −0.01). All timing together costs −0.04 to −0.06.
* **Pause.** The pause carries the model. Without it the AUC is 0.67–0.74 and the gap F1 collapses (the classifier sees no time gap and inserts almost nothing: 0.00 gap F1 with the mean pause). The vectors can be replaced with almost no loss in the where (AUC −0.01), though the typed F1 does drop (0.303 to 0.10–0.17), so the words matter for the what.
* The inserted-any rates by type under the interventions (CSV) show the same: for the pause model, replacing the pause drops every type to 0.00; replacing the vectors keeps 0.78–0.95 for repair, false start and filler.

### 3. Where versus what (Part C)

AUC of "something was removed here", then the share of gaps with a gold unit in the vocabulary where the highest-scoring non-none class is the gold first unit. The most-frequent-unit column is an oracle-type baseline (it knows the gold type and always picks that type's most frequent unit), so it is not a fair competitor; it shows how much of each type is a single unit.

| Type | AUC inside utterances: text / duration / pause | What, top 1: text / duration / pause | Most-frequent unit of the type |
|---|---|---|---|
| hesitation | 0.80 / 0.90 / 0.99 | 0.59 / 0.51 / 0.50 | 0.74 |
| discourse marker | 0.84 / 0.86 / 0.99 | 0.14 / 0.20 / 0.22 | 0.35 |
| backchannel | 0.75 / 0.80 / 0.98 | 0.19 / 0.21 / 0.30 | 0.32 |
| repetition | 0.77 / 0.82 / 0.99 | 0.57 / 0.79 / 0.80 | 0.99 |
| repair | 0.77 / 0.77 / 1.00 | 0.00 / 0.01 / 0.06 | 0.96 |
| false start | 0.89 / 0.82 / 0.99 | 0.00 / 0.00 / 0.00 | 0.11 |

The pause model's *where* is near perfect for every type, including repair and false start (0.99–1.00), but its *what* is not better than the text model's for hesitation, and for repair and false start it is nearly zero. The where of repair and false start is solved by the pause, not by understanding repair.

### 4. The pause as a leak (Part D)

AUC of single features for "any insertion" against none (all gaps / inside utterances): log pause 0.970 / 0.979; pause above 20 ms 0.943 / 0.966; duration of the word before 0.715 / 0.690; relative duration before 0.716 / 0.703; duration of the word after 0.474 / 0.500. For hesitations the relative duration of the word before is 0.84 / 0.87.

The decile table (CSV) collapsed to two non-empty bins, because 90% of the gaps have exactly zero time between the two words: the lowest 90% of inside-utterance gaps have a gold insertion rate of 0.005 (pause model predicts 0.006; text 0.126; duration 0.087), the top 10% (10,608 gaps) 0.517 (predicted: pause 0.760; text 0.412; duration 0.459). About 92% of the inside-utterance insertions are in the top bin. The time between two kept words is exactly zero in the alignment unless a word was removed or there is silence, so the feature marks removed words directly. The top bin holds about as many non-insertion gaps as insertion gaps; Finding 6 shows that these are silences and noise.

### 5. The pointer test (Part E)

Share of gaps with a copy pointer among the predicted units (500 gold repetition gaps; 500 gaps without insertion as control; the share with anything inserted is in the CSV):

| Condition | text | duration | pause |
|---|---|---|---|
| repetition gaps, original | 0.21 | 0.39 | 0.75 |
| word after: other common word | 0.28 | 0.34 | 0.67 |
| word after: nonce word | **0.03** | **0.04** | **0.30** |
| word before: nonce word | 0.29 | 0.45 | 0.79 |
| no insertion, original | 0.04 | 0.05 | 0.02 |
| no insertion, word after: common word | 0.13 | 0.14 | 0.02 |
| no insertion, word after: nonce word | 0.01 | 0.00 | 0.00 |

* The pointer needs the word after the gap to be a real word: a nonce word removes it in all three (text 0.21 to 0.03, duration 0.39 to 0.04, pause 0.75 to 0.30), as in the fine-tuned restorer (Q3, Finding 5). A common word keeps it (0.28 / 0.34 / 0.67), so it works on any plausible word, not on the real repeated word.
* The word before the gap has no effect (0.29 / 0.45 / 0.79 against 0.21 / 0.39 / 0.75). The classifiers could compare the two vectors, but none does it: no repetition-specific comparison with the preceding word is used.
* For the text and duration models, putting a common word in a gap without an insertion raises the pointer rate threefold (0.04 to 0.13, 0.05 to 0.14) and the rate of any insertion even more (text 0.14 to 0.43), so those models insert on a word-driven prior. For the pause model nothing changes there (0.02 and 0.04 to 0.02 and 0.04): without a time gap it does not insert, whatever the words.
* The pause model's pointer rate drops to 0.30 with a nonce word, not to 0.03, and it still inserts in 0.78 of the cases: the insertion is decided by the pause and only the choice of unit by the word.

### 6. Splitting the time-gap gaps by what is in the gap (inference only)

The ten percent of gaps with a time gap above 20 ms were split using the original token stream (the removable words, `NOISE` tokens and nothing between the two kept words). The pause restorer was run locally on its published weights (`timing_restorer/pause`), on the same 2,952 test windows. Scripts: `interp/scripts/pause_gap_categories.py` (the categories) and `interp/scripts/pause_gap_split.py` (the scoring); tables: `interp/interp_outputs_q3c_timing/pause_split_table.csv` and `pause_split_by_gaplength.csv`.

| Category | Gaps | Share of scored gaps | Gold insertion rate | Pause model inserts | Median gap (s) |
|---|---|---|---|---|---|
| no time gap | 93,487 | 0.819 | 0.002 | 0.002 | 0.00 |
| time gap, removed word(s) | 9,503 | 0.083 | 1.000 | 0.846 | 0.88 |
| time gap, removed word(s) and noise | 953 | 0.008 | 1.000 | 0.939 | 5.65 |
| time gap, noise only | 587 | 0.005 | 0.000 | 0.632 | 1.11 |
| time gap, silence only (nothing in the stream) | 9,552 | 0.084 | 0.000 | 0.453 | 0.44 |

* **Where the leak is.** 98% of the gold insertions have a time gap (10,456 of 10,631), and every removed word that is scored leaves one (the gap is at least 0.9 times the removed word's own time in all cases). The remaining 175 insertions have no time gap and the model finds almost none of them (it inserts in 0.2% of the no-gap gaps).
* **The time-gap gaps without a removed word are as many as those with one.** Silence-only gaps (9,552) and noise-only gaps (587) are 10,139 gaps against 10,456 with a removed word. The earlier guess that the false insertions come from silence and noise is confirmed: **91% of the pause model's false insertions are in silence-only gaps and 8% in noise-only gaps**; the no-gap gaps give 1.5% and the removed-word gaps none.
* **What the model adds beyond "there is a time gap".** The rule "insert wherever the time gap exceeds 20 ms" has gap P/R/F1 0.508 / 0.973 / 0.667. The pause model has 0.655 / 0.844 / 0.737, so about 0.07 of its F1 is more than the rule, bought by not inserting in 55% of silence gaps and 37% of noise-only gaps (at the price of missing 15% of the removed-word gaps). On the time-gap gaps alone its F1 is 0.742, against 0.673 for always inserting.
* **How it tells a removed word from a silence.** Within the time-gap gaps the model's score separates removed-word gaps from the others with AUC 0.81, the log pause alone with AUC 0.71 (the durations of the neighbouring words are uninformative here: 0.46 and 0.45). The longer the gap, the more often the gold has an insertion and the more the model inserts (gap length 0.02–0.1 s: gold 0.22, model 0.10; 0.1–0.25 s: 0.32 and 0.45; 0.25–0.5 s: 0.39 and 0.67; 0.5–1 s: 0.45 and 0.68; above 1 s: 0.75 and 0.80). Short gaps are mostly silence and the model inserts too rarely in them or, from 0.1 s on, too often.
* **Types.** Almost every gap of every type has a time gap: hesitation 3,509 of 3,543, discourse marker 2,275 of 2,369, backchannel 1,230 of 1,266, repetition 2,525 of 2,528, repair 218 of 219, false start 90 of 91. The model inserts in 0.83–0.97 of them. The mechanism therefore does not distinguish types: it finds the removal, not the type.

**Reading.** The pause model is a time-gap detector that is partly (0.07 F1; AUC 0.81 against 0.71 for the pause alone) refined by the words and the length of the gap; the alignment-derived time gap carries almost everything. Its remaining errors are the silences that look like removals.

### 7. The same split for the text, duration and fine-tuned restorers

Same categories and the same test gaps, now for all four models (scripts: `interp/scripts/timing_gap_split_all_models.py`; table: `interp/interp_outputs_q3c_timing/split_all_models.csv`). The fine-tuned restorer (`restorer/`, bias 2.0) was run on the same windows and has no timing input. Insertion rate by category, inside utterances only (so the utterance start, where the backchannel prior dominates, does not mix in):

| Gaps inside utterances | n | text | duration | pause | fine-tuned |
|---|---|---|---|---|---|
| no time gap | 93,181 | 0.121 | 0.081 | 0.000 | 0.044 |
| silence only | 6,544 | 0.335 | 0.376 | 0.502 | 0.156 |
| noise only | 290 | 0.341 | 0.400 | 0.710 | 0.169 |
| removed word(s) | 5,822 | 0.469 | 0.514 | 0.863 | 0.293 |

Where the false insertions are (share of each model's false insertions; the count is in the first row):

| | text | duration | pause | fine-tuned |
|---|---|---|---|---|
| false insertions | 16,931 | 13,220 | 4,769 | 7,611 |
| no time gap, inside utterances | 0.664 | 0.570 | 0.000 | 0.539 |
| silence only, inside utterances | 0.129 | 0.186 | 0.689 | 0.134 |
| silence only, at utterance starts | 0.176 | 0.205 | 0.218 | 0.280 |
| noise only (inside and start) | 0.023 | 0.029 | 0.078 | 0.037 |

* **The pause model's errors are the silences; the others' are not.** 91% of the pause model's false insertions are in silence-only gaps and none in the no-gap gaps inside utterances. For the text, duration and fine-tuned models, 54–66% are in the no-gap gaps, simply because these are 80% of all gaps, and 13–19% in silence gaps inside utterances.
* **Silences still attract insertions in the models that never see time.** Inside utterances, the fine-tuned restorer inserts in 0.156 of silence-only gaps against 0.044 of no-gap gaps (3.5 times), the text model in 0.335 against 0.121 (2.8 times), the duration model 0.376 against 0.081 (4.6 times). A silence is a clause boundary or a hesitation point, where fillers and repetitions are plausible, so the alignment time gap and the language prior point to the same places. The pause model's use of the time gap is a stronger, direct version of what the language-only models infer from text.
* **Removed word versus silence, with both having a time gap.** The score separates removed-word gaps from silence and noise gaps with AUC 0.62 (text), 0.63 (duration), 0.64 (fine-tuned) and 0.81 (pause). The fine-tuned restorer has the best language-only separation, and a language-only model cannot reach the pause model's level.
* **The "rule" gap F1.** "Insert wherever the time gap exceeds 20 ms" has F1 0.667, above the text (0.427), duration (0.485) and fine-tuned (0.491) restorers and below the pause model (0.737). The rule uses nothing but the alignment of the full transcript.
* **At utterance starts** (3,681 removed-word gaps, 3,008 silence-only gaps), the text and duration models insert in 0.995 and 0.979 of the removed-word gaps but also in 0.99 and 0.90 of the silence-only gaps: that is the backchannel prior. The fine-tuned restorer inserts in 0.90 and 0.71, the pause model in 0.82 and 0.35, so only the pause model uses the time to separate them.
* **Silence gap length (silence-only gaps only).** The language-only models insert in 0.15–0.34 of silence gaps of 0.02–0.25 s but in 0.75–0.97 of those longer than 1 s (fine-tuned 0.75, text 0.97, duration 0.91; long silences are probably turn boundaries at utterance starts, which was not separated out); the pause model inserts in 0.29 and 0.51.

### 8. Swapping the pause inputs of the pause restorer (inference only)

The three pause inputs (log pause, the flag "more than 20 ms", the flag "no interval") of chosen gaps were replaced by those of randomly drawn gaps of another category; everything else, including the BERT vectors, was left alone. Gaps are inside utterances (5,822 removed-word gaps, 6,544 silence-only gaps, 93,181 gaps without a time gap; the random draws are averaged over 5 repetitions). Script: `interp/scripts/pause_input_swap.py`; tables: `interp/interp_outputs_q3c_timing/pause_swap_cross.csv` and `pause_swap_length_matched.csv`.

| Swap | Gaps | Inserts before | Inserts after |
|---|---|---|---|
| removed-word gaps get the pause inputs of a random silence gap | 5,822 | 0.863 | 0.729 |
| removed-word gaps get "no time gap" | 5,822 | 0.863 | 0.000 |
| silence gaps get the pause inputs of a random removed-word gap | 6,544 | 0.502 | 0.677 |
| silence gaps get "no time gap" | 6,544 | 0.502 | 0.000 |
| no-gap gaps get the pause inputs of a random removed-word gap | 93,181 | 0.000 | 0.810 |
| no-gap gaps get the pause inputs of a random silence gap | 93,181 | 0.000 | 0.664 |

* **A time gap is necessary and nearly sufficient.** Without it no gap gets an insertion, whatever the words (0.000), and with the time gap of a removed word 81% of the 93,181 gaps that never had one get an insertion, with that of a silence 66%. The BERT vectors alone do not produce insertions.
* **The length of the time gap carries part of the difference between removed words and silences.** Swapping the pause inputs between the two categories closes 37% of the difference in the insertion rate of the removed-word gaps (0.863 to 0.729) and 48% of that of the silence gaps (0.502 to 0.677), as a share of the 0.36 difference between the categories. The rest of the difference (the removed-word gaps still get 0.729 against 0.502 for silences, with the silence length) comes from the words.
* **At the same length the model still prefers the removed-word gaps.** Ten bins of gap length (equal-frequency over the 12,366 inside time-gap gaps) show the model inserting more in removed-word gaps than in silence gaps in every bin (for example 0.31 against 0.14 at 0.02–0.13 s, 0.77 against 0.46 at 0.19–0.25 s, 0.97 against 0.73 at 0.54–0.67 s). Exchanging the pause inputs between categories inside a bin changes nothing (removed 0.863 to 0.861; silence 0.502 to 0.501; gap F1 0.737 to 0.737), which is expected, since the pause inputs of equal-length gaps are the same numbers, and confirms that the difference at equal length comes from the vectors, that is from the words and their context.
* **The length matters for the score only a little.** Permuting the pause inputs among all inside time-gap gaps, which keeps the time-gap flag and changes only the length, lowers the gap F1 from 0.737 to 0.699 and the typed F1 from 0.303 to 0.278. Taken with the rule "time gap above 20 ms" (F1 0.667), the 0.07 above the rule comes in about equal parts from the length (about 0.04) and from the words (about 0.03).

**Reading.** The restorer's decision rests on whether a time gap exists (almost everything), then on how long it is (a small part), then on the words around the gap (about as large a part as the length). This agrees with Findings 2 and 6.

### 9. What in the words separates removed-word gaps from silences (patching and probes)

Same gaps as Finding 8 (inside utterances, 5,822 removed-word and 6,544 silence-only gaps), now with the pause inputs kept and the BERT vectors changed, and with linear probes on the vectors. Script: `interp/scripts/pause_vector_probe.py`; tables: `interp/interp_outputs_q3c_timing/probe_patch_vectors.csv`, `probe_auc.csv`, `probe_words_next.csv`, `probe_words_previous.csv`. The probes are logistic regressions on frozen features, as in Q4b; no model is trained or changed.

**Patching the vectors** (the vector of a gap is replaced by that of a random gap of the other category in the same length bin, so that the length is matched; mean of 3 draws):

| Gaps | Inserts before | vector before replaced | vector after replaced | both replaced |
|---|---|---|---|---|
| removed-word gaps, vectors of a silence gap | 0.863 | 0.831 | 0.754 | 0.688 |
| silence gaps, vectors of a removed-word gap | 0.502 | 0.562 | 0.604 | 0.691 |

The vector of the word after the gap carries more of the difference than the vector of the word before it (a change of 0.11 against 0.03 for removed-word gaps and 0.10 against 0.06 for silence gaps). Exchanging both vectors moves the rates about halfway to those of the other category (0.863 to 0.688 against 0.502; 0.502 to 0.691 against 0.863). Replacing both vectors by the mean over all gaps drops the rates to 0.222 and 0.016, so the vectors are needed even to keep the insertion, which has to do with the classifier being used outside its inputs.

**Linear probes** for "removed-word gap" against "silence gap" with a length control (5-fold, grouped by window):

| Features | AUC | Mean AUC within length bins |
|---|---|---|
| gap length only | 0.706 | 0.522 |
| length + next word (one-hot) | 0.725 | 0.620 |
| length + previous word (one-hot) | 0.699 | 0.579 |
| length + both words | 0.702 | 0.609 |
| length + BERT vector after | 0.747 | 0.642 |
| length + BERT vector before | 0.735 | 0.620 |
| length + both BERT vectors | 0.736 | 0.636 |
| both BERT vectors, shuffled labels | 0.511 | 0.511 |
| (the pause model's own score) | 0.799 | 0.732 |

* **The words carry the signal, mostly the next word.** At equal length, the identity of the next word alone gets AUC 0.62, and the vector of the next word 0.64; the previous word and its vector add little.
* **The vectors add only a little to the word identity**, so the vectors seem to mostly carry the identity of the word after the gap (the context adds about 0.02).
* **The model uses more than a linear function of these features.** Its own score has a within-length AUC of 0.73 against 0.64 for the best linear probe. The probes have fixed regularisation, one run and no intervals, so they show what is linearly available, not what the model uses.

**Which words** (among time-gap gaps, share that holds a removed word, n at least 80; the pause model's insertion rate in brackets). Next word: so 0.02 (0.01), well 0.15 (0.08), but 0.20 (0.15), yeah 0.24 (0.15), and 0.28 (0.49); against it 0.64 (0.96), it's 0.64 (0.95), i 0.60 (0.83), a 0.67 (0.88), of 0.69 (0.85). Silences fall in front of discourse starters and conjunctions (so, well, but, yeah, and), where a pause is natural and nothing was removed; removed words stand in front of pronouns and function words (it, it's, I, a, of), where fillers and repetitions occur mid-clause. The model follows this pattern closely, with `and` as its largest miss (0.28 removed, 0.49 inserted). After a word: and 0.61, but 0.61, know 0.59, because 0.59 against a 0.34, so 0.35, I 0.35, that 0.38.

**Reading.** At equal gap length the pause model separates removed words from silences mainly through the next word: a lexical prior about where the speaker pauses without a disfluency (before conjunctions and discourse starters) and where the pause hides a removed word (before function words). This is the same kind of information that the language-only restorers use (Finding 7), which is why those get AUC 0.62–0.64 and the pause model 0.73 within length bins.

### 10. Substituting the next word by a word of the other class (all four models)

Finding 9 found that the next word separates removed-word gaps from silences. To test it causally, the word after the gap was replaced in the text by a word of the other class and the window re-embedded (the timing inputs were left as they were). Classes: **conjunctions and discourse starters** (so, well, but, yeah, and, because) and **pronouns and function words** (it, it's, I, a, of, in, that's, I'm). The control replaces the word by another word of its own class; both draws follow the observed frequencies of the words, so "and" and "I" are drawn as often as in the data. Inside utterances, at most 1,500 gaps per row. Script: `interp/scripts/word_class_substitution.py`; table: `interp/interp_outputs_q3c_timing/wordclass_substitution.csv`. Insertion rate:

| Gaps | n | Model | Original | Same-class word | Other-class word |
|---|---|---|---|---|---|
| silence, before a conjunction | 1,108 | text | 0.27 | 0.33 | 0.56 |
| | | duration | 0.28 | 0.28 | 0.49 |
| | | pause | 0.24 | 0.26 | **0.65** |
| | | fine-tuned | 0.07 | 0.09 | **0.33** |
| removed word, before a conjunction | 349 | text | 0.49 | 0.42 | 0.63 |
| | | duration | 0.44 | 0.38 | 0.59 |
| | | pause | 0.65 | 0.57 | 0.87 |
| | | fine-tuned | 0.19 | 0.17 | 0.38 |
| silence, before a function word | 804 | text | 0.58 | 0.64 | 0.55 |
| | | duration | 0.66 | 0.65 | 0.51 |
| | | pause | 0.74 | 0.76 | **0.47** |
| | | fine-tuned | 0.32 | 0.38 | 0.38 |
| removed word, before a function word | 1,328 | text | 0.60 | 0.68 | 0.65 |
| | | duration | 0.70 | 0.63 | 0.59 |
| | | pause | 0.94 | 0.93 | 0.75 |
| | | fine-tuned | 0.41 | 0.45 | 0.47 |

* **A function word in place of a conjunction raises the insertions in all four models**, also where nothing was removed: in silence gaps from 0.24 to 0.65 (pause) and from 0.07 to 0.33 (fine-tuned). The next word is therefore a cause of the insertion, not a correlate. The control (another conjunction) keeps the rates close to the originals (changes of at most 0.09), so it is the class and not the substitution.
* **A conjunction in place of a function word lowers the insertions only in the pause and duration models** (pause 0.74 to 0.47 in silence gaps and 0.94 to 0.75 in removed-word gaps; duration 0.66 to 0.51 and 0.70 to 0.59), and not in the text and fine-tuned models (0.32 to 0.38 and 0.41 to 0.47 for the fine-tuned restorer; the text model about the same). The effect of the class is therefore asymmetric: for the language-only models a function word creates the insertion, while a conjunction does not remove it, since these gaps often have other cues (the preceding word).
* **The fine-tuned restorer has the lowest rates but the same direction** (silences before conjunctions 0.07, 0.33 with a function word). It uses the same word prior as the models that have timing inputs.

**Reading.** The word after the gap causes part of the decision to insert in all four models: pronouns and function words invite an insertion, conjunctions and discourse starters do not, and the pause model combines this prior with the time gap. This confirms the correlational result of Finding 9 and the lexical dependence of the copy pointer in Finding 5.

## Interpretation

The pause restorer's high scores (gap F1 0.737, against 0.491 for the fine-tuned restorer) are due to the alignment time gap, which tells the model where a word was removed, not to better language modelling. When that input is replaced it falls below the text-only model. A fair comparison with the fine-tuned restorer is therefore the text and duration models (gap F1 0.43 and 0.49 against 0.49), which sit below or at its level with the BERT encoder frozen. Duration information adds a small amount (AUC +0.03) through the word before the gap, a plausible prosodic cue (lengthening before a filler). The choice of what to insert is weak in all three and rests on the next word, as in the fine-tuned restorer.

## Limits

* **One run per variant**; no intervals. The AUC differences of a few hundredths should be read with that in mind.
* **Replacement tests.** Mean and shuffle replacements are out of the training distribution for the pause inputs (a mean pause is positive and rare), so the collapse of the F1 partly measures the classifier's reaction to an impossible input; the AUC changes are the safer reading, and the single-feature AUCs are independent of the classifier.
* **The decile table collapsed** into two bins because of the ties at zero time; the split in Finding 6 replaces it. The categories come from the token stream: "silence only" means no token between the kept words, which may include untranscribed sound that the alignment did not keep.
* **Types.** The "what" tables take the highest-scoring class in slot 1, which includes classes of every type; they measure type and unit together. The baseline is an oracle on the type.
* **Word-class substitution (Finding 10).** Two small word lists chosen from the frequent words of Finding 9, one substitution per gap, ungrammatical text in some cases, the durations of the replaced word kept. The same-class control is a distribution control, not a no-change control.
* **Pointer test.** One substitution per gap, five nonce words, 500 gaps; the timing inputs were left unchanged, so the pause model's behaviour under a nonce word shows what the words add on top of the pause. The frozen vectors were rounded to float16 as in training.
* **Not tested here:** which BERT dimensions the classifier uses; a text-only fine-tuned restorer comparison at the same bias; attention is not relevant (the encoder is frozen and the classifier has no heads).

## Suggested next steps

* (Done, Findings 6 and 7.)
* (Done, Findings 8 to 10.) What remains: the substitution test with the timing inputs of the replaced word recomputed (the relative durations depend on the word); substitution of the word before the gap; the same test on the repair and false-start gaps.
* Compare the text and duration restorers with the fine-tuned restorer at matched bias and on the same types, for the "frozen versus fine-tuned" statement for the restorer, as Q5 does for the tagger.
