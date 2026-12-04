# Interpretability, Question 4: how do the two fine-tuned encoders differ from each other and from pretrained BERT?

Models: `tagger/` and `restorer/` in `imradhe/cl2-disfluency-restoration-models`, both `bert-base-uncased` plus a linear head, fine-tuned with the same recipe (AdamW, learning rate 3e-5 for the encoder and 20 times that for the head, linear warm-up and decay; the tagger for 2 epochs, the restorer for 3) but for different jobs. The tagger labels every word of a verbatim transcript; the restorer reads a cleaned transcript and predicts insertions at each gap.

## Research questions

The study is a mechanistic interpretability analysis of the two models, in four questions: **Q1** how the tagger finds repetitions, repairs and false starts; **Q2** whether the tagger implements the labelling rules or uses shortcuts (both in `reports/interp_q1_tagger_repairs.md`); **Q3** how the restorer decides where to insert and what (`reports/interp_q3_restorer.md`); **Q4** how the two fine-tuned encoders differ from each other and from the pretrained BERT (this report).

**Q4 asks:** earlier questions found that the heads that matter for the two models hardly overlap (0–2 of the top 10). Do the two encoders also differ in *where* they changed from the base and *how*? Parts of the notebook map to this as follows: **A** where the weights moved and whether the two models moved in the same direction; **B** how similar the layers of base, tagger and restorer are on the same text; **C** which heads changed their attention; **D** whether the heads found important in Q1 and Q3 are among those that changed most; **E** whether the important heads transfer between the two models.

## Summary

Both models stayed close to the base in weight space (relative change 2.7% for the tagger, 3.2% for the restorer), but they moved in nearly orthogonal directions, and their top-layer representations ended up very different from each other (linear CKA 0.24 at the last layer, against 0.34 and 0.43 to the base). Each model's most-changed mid-layer heads include its own important heads, which a layer-matched control confirms for weight change. The heads do not transfer: ablating the other model's top-10 heads does about what random heads do, with one exception (the restorer's heads dent the tagger's repair recall). Attention changes most in layers 10–11 in both models and in the same heads, which are not the important heads found earlier.

A follow-up test of the proposal that this top-layer change is a generic adaptation to the new head (Q4b, Finding 6) supports it only in part. The task information is already linearly available by layers 6–9 in both models and the top layers add little to it. The restorer's top-layer heads are not needed. But the tagger's false-start computation (and some repair) does use layers 10–11: removing their 24 heads costs as much as removing the tagger's own important heads, and replacing them by the restorer's layers breaks false start and repair, whereas replacing them by the base's layers hardly hurts. So the top-layer change is not simply a format adapter shared by both models.

Patching the layer 10–11 heads on the single-cue pairs of Q2b (Q4c, Finding 7) locates the tagger-specific part: four heads of layer 11 (L11H2, L11H3, L11H4, L11H8) that read the partial word. Together they destroy about 0.20–0.26 and restore about 0.42 of the false-start cue effect, about five times what four random heads of the same layers do. Layer 10 as a whole, where six of the ten most-changed heads sit, contributes about as much as four random heads. The layer 10–11 heads are not special for repetition or repair. So the cue-specific signal passes through a small set of layer 11 heads, not through most of the attention change in layer 10.

Swapping those four heads between the models (Q4d, Finding 8) shows that they do not by themselves explain why the restorer's top layers break the tagger's false start. Putting the restorer's versions of the four heads into the tagger reproduces only about 16% of that loss (a drop of 0.07 of 0.45); putting the tagger's four heads back into the broken variant recovers 36% (13% for four random heads). Restoring all 24 attention heads of layers 10–11 recovers about 84%, but Finding 9 shows that this does not make the loss "mainly attention". The four heads are the main readers of the cue, but they explain only part of the loss.

Separating function from compatibility for layer 10 (Q4e, Finding 9) does not support the idea that layer 10 supplies a format that the layer 11 heads expect. Mean-ablating layer 10 costs the tagger 0.08 of its false-start recall and swapping its attention for the restorer's 0.07; mean-ablating layer 11 costs 0.40 but swapping its attention only 0.11, for the restorer's heads and for the base's alike. Swapping both layers costs the sum of the singles (interaction +0.01 [−0.05, 0.06]). The large loss of the restorer's complete layers (0.45) is not a sum of attention (0.19) and the rest (about 0.07): the restorer's attention and its feed-forward and layer-norm parts together do far more damage than either alone, and mixed combinations lose less than the pure restorer layers, so it is not a mismatch between parts of different origin.

## Notebooks

| Notebook | Outputs |
|---|---|
| `notebooks/mech_interp_q4_compare_encoders.ipynb` | `interp/interp_outputs_q4/` |
| `notebooks/mech_interp_q4b_top_layers.ipynb` | `interp/interp_outputs_q4b/` |
| `notebooks/mech_interp_q4c_top_layer_heads.ipynb` | `interp/interp_outputs_q4c/` |
| `notebooks/mech_interp_q4d_swap_layer11_heads.ipynb` | `interp/interp_outputs_q4d/` |
| `notebooks/mech_interp_q4e_layer10_function_vs_compat.ipynb` | `interp/interp_outputs_q4e/` |

The Q4c outputs come from a run on CPU against the tagger weights downloaded in an earlier session, not from Colab. The Q2b pair construction in that run reproduced the Colab pair counts exactly (106, 17, 34, 33), which indicates that the weights are the same; the notebook has not been run on Colab. A first pass had a bug in the group tables (point estimates averaged over all pairs); the numbers here are from the corrected run.

Part D's layer-matched control (Finding 4) was computed from the saved `attention_js.npz` and `head_weight_change.npz` after the Colab run and has since been added to the notebook as a cell (output `importance_vs_change_layer_matched.csv`); the notebook with that cell was smoke-tested but not re-run on Colab.

Methods: relative weight change per layer and component and the cosine between the tagger's and the restorer's changes; per-head weight change (the query, key and value rows and the output columns of each head); linear CKA per layer on 3,500 word positions; per-head Jensen-Shannon divergence between attention distributions, averaged over query rows and snippets; percentile-rank tests of the Q1 tagger top-15 and Q3 restorer top-15 heads against all 144 heads (permutation null); mean-ablation of each model's top-10 heads in the other model against 20 random sets of 10 (95% bootstrap intervals over snippets for the tagger and over windows for the restorer). The text is the 360 spot-check snippets, verbatim (the tagger's input) and cleaned (the restorer's input), and for the restorer ablation 400 of the Q3 evaluation windows (converted from the older slot format, without turn boundaries; see the Q3 report).

Q4b methods (Finding 6): mean-ablation of the 10 heads of layers 10–11 whose attention changed most from the base (Jensen-Shannon divergence on the model's own kind of input), of all 24 heads of those layers, of the model's own top-10 important heads, and of 20 random sets of 10 heads in layers 10–11 and anywhere; replacement of layers 10–11 (the attention sub-block only, or the whole layers) by the base's or by the other fine-tuned model's, read out with the original trained head and with a freshly fitted linear probe; and fresh probes at layers 0, 2, 4, 6, 8, 9, 10, 11 and 12 of the base, tagger and restorer encoders. Probes are ridge-regression classifiers on standardised features (fixed regularisation 100), scored by area under the ROC curve over 4 folds that never split a snippet or window. Tagger tasks (on the verbatim snippets): word is REPETITION, REPAIR, FALSE_START or any of these. Restorer tasks (on 300 evaluation windows, cleaned input, up to 3,000 empty gaps plus all gaps with an insertion): gap has an insertion, a hesitation, or a repetition.

Q4c methods (Finding 7): the Q2b single-cue pairs of the tagger (break the copy, replace the repair cue, replace the partial word, replace the clause starter; same length; only pairs that flip the tag: 106, 17, 34 and 33). Noising and denoising patches of each of the 24 heads of layers 10–11, at the reparandum words (`R`) and at the changed cue word (`S`); patches of head groups at the reparandum words (L11H2; L11H2+H4; L11H2, H3, H4; L11H2, H3, H4, H8; all of layer 10; all of layer 11; all 24 heads of layers 10–11; the ten most-changed heads of layers 10–11 from Q4b; all heads of layers 6–9 and of layers 0–5) against random head sets (4 and 12 heads of layers 10–11, 24 heads of layers 0–9; 20 draws each); attention from the reparandum words to the changed word. Effects are the share of the original-versus-changed logit gap destroyed (noising) or restored (denoising); intervals are 95% bootstrap over pairs.

Q4d methods (Finding 8): swapping a head means copying its parameters from the other model: the rows of the query, key and value matrices (and their biases) that belong to the head and the columns of the attention output matrix; feed-forward layers, layer norms and the output bias are untouched. On the tagger (trained tagger head, 360 snippets): the restorer's versions of L11H2, L11H3, L11H4, L11H8 put in; controls (the other 8 heads of layer 11, all of layer 11, all of layer 10, 4 random heads of layers 10–11, 10 draws); the four heads split into query and key (attention pattern) and value and output (content); and a rescue, starting from the tagger with the restorer's whole layers 10–11 (the Q4b variant) and putting back the tagger's four heads, all of layer 11, all 24 attention heads of layers 10–11, 4 random heads, or the two halves of the four heads. On the restorer (trained restorer head, converted windows): the tagger's four heads put in; the tagger's whole layers 10–11 put in, then the restorer's four heads put back. Recall drops are paired against the unchanged model with 95% bootstrap intervals over snippets (tagger) or windows (restorer); the notebook checks at the end that all swaps were undone.

Q4e methods (Finding 9): on the tagger (trained tagger head, 360 snippets, recall drop per class with paired 95% bootstrap intervals over snippets), (1) mean-ablation of all 12 heads of layer 10, of layer 11, of both, and of 12 and 24 random heads (10 draws), which removes input-specific information but keeps a typical format; (2) donor swaps of the attention heads (query, key, value, output) of layer 10, layer 11 and both layers from the restorer and from the base, with the interaction `drop(both) − drop(10) − drop(11)` and a paired bootstrap interval; (3) the same swaps split into query and key and value and output, for layer 10 and for both layers. The notebook checks that all swaps were undone.

The important-head lists are hard-coded: the tagger's top 15 by noising effect from Q1, and the restorer's top 15 by mean ablation effect over hesitation, discourse-marker, backchannel and repetition gaps from Q3 (L6H11, L7H4, L7H0, L6H3, L11H8, L9H6, L7H11, L8H11, L6H9, L5H10, L10H9, L7H9, L8H1, L6H7, L9H8). The two top-10 sets used in the transfer test share no head.

## Findings

### 1. Weights: small steps, in different directions (Part A)

* **Size.** Relative change of the whole encoder: tagger 0.0266, restorer 0.0324. Both are small, which confirms that both models started from `bert-base-uncased`. The restorer moved about 20% more, which may reflect its extra epoch and its larger head (about 330 classes × 3 slots) rather than the task.
* **Where.** By layer, relative change is largest in layers 0–8 (tagger 2.6–2.9%, restorer 2.6–3.4%) and smaller in layers 9–11 (tagger 1.7–2.1%, restorer 2.3%). Attention output, value and the feed-forward matrices changed most (3–5%); query and key about 3%; layer norms about 0.2%.
* **Direction.** The cosine between the tagger's and the restorer's weight changes is 0.07–0.10 per layer (0.01–0.10 for the individual attention and feed-forward matrices). The changes are nearly orthogonal. The one exception is the layer norms (0.2–0.34), a small shared adaptation.
* **Per head.** The per-head weight changes of the two models correlate with Spearman 0.78: the same heads tend to change more in both. The most-changed heads of each model include its own important heads: tagger L2H6, L5H0, L1H11, L7H1 (all Q1 heads); restorer L6H3, L6H11, L6H9, L5H10, L7H4 (all Q3 heads).

### 2. Representations: the models agree in the lower layers and diverge in the top ones (Part B)

Linear CKA between the same layer in two models (1 = identical), verbatim input; the cleaned input gives the same pattern:

| Layer | base vs tagger | base vs restorer | tagger vs restorer |
|---|---|---|---|
| 0 | 1.00 | 1.00 | 1.00 |
| 4 | 0.91 | 0.95 | 0.90 |
| 8 | 0.64 | 0.71 | 0.52 |
| 10 | 0.45 | 0.48 | 0.30 |
| 12 | 0.34 | 0.43 | **0.24** |

* The top-layer representations moved the most even though the top-layer weights moved the least in relative terms (Finding 1). Small changes accumulate through the layers.
* The two fine-tuned models are less similar to each other than either is to the base, at every layer from 4 upwards.
* Each model moves further from the base on its own kind of input at layers 6–10. At layer 8: tagger 0.64 on verbatim against 0.70 on cleaned input; restorer 0.61 on cleaned against 0.71 on verbatim.

### 3. Attention: the top two layers were reorganised in both models (Part C)

Mean Jensen-Shannon divergence between attention distributions (0 = identical), averaged over heads in a layer, verbatim input:

| Layer | base vs tagger | base vs restorer | tagger vs restorer |
|---|---|---|---|
| 0 | 0.015 | 0.006 | 0.023 |
| 4 | 0.077 | 0.035 | 0.070 |
| 8 | 0.108 | 0.094 | 0.120 |
| 10 | 0.179 | 0.233 | 0.311 |
| 11 | 0.140 | 0.203 | 0.272 |

* Divergence grows with depth, with a sharp rise at layers 10–11. The restorer changed attention more than the tagger there.
* The most-changed heads are the same for both models (L10H6, L10H9, L10H11, L10H1, L11H1, L10H5), and the tagger–restorer divergence is largest in them (L11H1 0.44, L10H1 0.43, L10H6 0.36). These heads are not on the Q1 or Q3 important-head lists.

### 4. Is change where the importance is? (Part D)

Mean percentile rank of a model's important heads among all 144 by change in that model (0.5 = chance). The first column is the original permutation test; the layer-matched test draws, for each important head, a random head from the same layer, because attention change grows with depth and a set of late-layer heads would rank high on it by that alone.

| Change measure (model) | Heads | Mean percentile | Original p | Layer-matched null mean | Layer-matched p |
|---|---|---|---|---|---|
| weight change (tagger) | tagger (Q1) | **0.71** | 0.001 | 0.55 | **0.0006** |
| weight change (tagger) | restorer (Q3) | 0.52 | 0.40 | 0.52 | 0.52 |
| weight change (restorer) | restorer (Q3) | 0.59 | 0.10 | 0.51 | **0.007** |
| weight change (restorer) | tagger (Q1) | 0.53 | 0.37 | 0.55 | 0.72 |
| attention change (tagger) | tagger (Q1) | 0.66 | 0.014 | 0.59 | 0.033 |
| attention change (tagger) | restorer (Q3) | 0.68 | 0.005 | 0.65 | 0.16 |
| attention change (restorer) | restorer (Q3) | 0.70 | 0.001 | 0.65 | 0.011 |
| attention change (restorer) | tagger (Q1) | 0.61 | 0.055 | 0.57 | 0.039 |

* **Weight change** picks out a model's own important heads, in both models, even after matching layers, and not the other model's.
* **Attention change** looked elevated for both models' heads in both models, but this is mostly explained by depth: after layer matching, the restorer's heads in the tagger drop to p = 0.16, and the own-model effects shrink to p = 0.03 (tagger) and 0.01 (restorer). The residual effect is small. The tagger heads in the restorer remain borderline (p = 0.039). Eight tests were run without a multiple-comparison correction.
* In my message when the Colab results arrived I read the weak original test for the restorer (p = 0.10) as weak evidence; the layer-matched version is clearer, because the restorer's weight change decreases with depth while its important heads sit in the middle layers.

### 5. The heads do not transfer between the models (Part E)

Recall drop when 10 heads are mean-ablated (own-model drops for reference; 95% intervals in brackets; random = mean of 20 random sets of 10):

| Model, class | Baseline recall | Own top-10 heads | The other model's top-10 heads | Random 10 |
|---|---|---|---|---|
| tagger, REPETITION | 0.81 | 0.35 [0.26, 0.44] | −0.02 [−0.04, 0.00] | 0.02 |
| tagger, REPAIR | 0.36 | 0.34 [0.21, 0.48] | **0.15** [0.08, 0.24] | 0.02 |
| tagger, FALSE_START | 0.65 | 0.45 [0.35, 0.55] | −0.02 [−0.06, 0.02] | 0.05 |
| tagger, fillers and partial words | 0.5–1.0 | 0.00–0.01 | 0.00–0.01 | 0.00 |
| restorer, hesitation | 0.14 | **0.12** [0.07, 0.18] | 0.01 [−0.01, 0.04] | 0.03 |
| restorer, discourse marker | 0.06 | 0.02 [−0.01, 0.06] | −0.04 [−0.08, 0.00] | −0.01 |
| restorer, repetition | 0.15 | 0.04 [−0.01, 0.09] | 0.03 [−0.00, 0.06] | 0.01 |
| restorer, no insertion (stays empty) | 0.90 | −0.03 [−0.06, −0.01] | 0.01 [0.00, 0.03] | 0.00 |

The tagger's heads do nothing measurable to the restorer, and the restorer's heads do nothing to the tagger's repetition, false start and fillers. The exception is the tagger's repair recall (0.15 [0.08, 0.24], against 0.02 for random heads). Repair is the tagger's most fragile class (baseline recall 0.36), and the restorer's heads that dent it are among those used for hesitation insertion; I did not look into why. The restorer's baseline recalls are low (0.06–0.15), so only the hesitation effect is clearly separate from random.

### 6. Testing the top-layer hypothesis (Q4b)

**Hypothesis** (from Findings 2 and 3): the change in layers 10–11 is a generic adaptation of the top of the network to feed a new head in place of the pretrained language-modelling head, common to both fine-tunings, and does not carry the task. Predictions: (1) the most-changed layer 10–11 heads are not needed; (2) the task information is already available before the top layers; (3) putting other top layers in breaks the trained head (it expects the fine-tuned format) but not a freshly fitted probe.

**(1) Are the most-changed layer 10–11 heads needed?** Recall drop when mean-ablated (95% intervals in the output CSVs). The most-changed heads of layers 10–11 are L10H11, L10H10, L10H9, L10H6, L11H8, L11H4, L10H0, L11H5, L11H2, L10H4 for the tagger and L10H1, L11H1, L10H5, L10H6, L10H11, L10H9, L11H11, L10H7, L10H10, L11H10 for the restorer; four heads (L10H6, L10H9, L10H10, L10H11) are on both lists.

| Tagger class | Most-changed 10 | All 24 heads of layers 10–11 | Own important 10 | Random 10 in layers 10–11 | Random 10 anywhere |
|---|---|---|---|---|---|
| REPETITION | −0.01 | −0.01 | 0.35 | 0.00 | 0.02 |
| REPAIR | 0.09 [0.04, 0.15] | 0.10 [0.04, 0.17] | 0.34 | 0.03 | 0.03 |
| FALSE_START | **0.23** [0.16, 0.30] | **0.46** [0.36, 0.57] | 0.45 | 0.15 | 0.07 |
| fillers, partial words | 0.00–0.01 | 0.00–0.01 | ≤ 0.01 | 0.00 | 0.00 |

| Restorer gaps | Baseline | Most-changed 10 | All 24 | Own important 10 | Random 10 in layers 10–11 |
|---|---|---|---|---|---|
| hesitation | 0.15 | 0.01 | 0.04 [0.01, 0.08] | 0.12 [0.07, 0.17] | 0.02 |
| discourse marker | 0.06 | 0.01 | −0.01 | 0.02 | 0.00 |
| repetition | 0.16 | 0.01 | 0.02 | 0.05 [0.01, 0.09] | 0.01 |
| no insertion (stays empty) | 0.87 | −0.01 | −0.02 | −0.05 | −0.01 |

In the tagger, repetition and fillers do not use these heads, but false start does: removing all 24 costs about as much as removing the tagger's own important heads (0.46 against 0.45), and the most-changed ten cost more than random heads of the same layers (0.23 against 0.15); repair shows a smaller effect. In the restorer the most-changed heads cost nothing beyond random heads, but the baseline recalls are low, so this test is weak.

**(2) and (3): replacing layers 10–11.** Reading out with the original trained head (share of gold words, or of gold gaps whose first slot is right):

| Tagger encoder | REPETITION | REPAIR | FALSE_START | fillers, partial words |
|---|---|---|---|---|
| fine-tuned | 0.81 | 0.36 | 0.65 | 0.50–1.00 |
| attention of layers 10–11 → base | 0.81 | 0.38 | 0.48 | unchanged |
| layers 10–11 → base | 0.83 | 0.44 | 0.56 | unchanged |
| layers 10–11 → the restorer's | 0.81 | 0.24 | **0.21** | unchanged (DM 0.72) |
| base encoder | 0.06 | 0.01 | 0.00 | 0.13–0.79 |

The trained head did **not** break when the base's top layers replaced the fine-tuned ones, which contradicts prediction (3) for the tagger. Replacing them with the restorer's layers keeps repetition and fillers but removes most of false start and repair, so the tagger's top layers hold tagger-specific false-start and repair content. For the restorer, reverting the layers changes how many insertions it makes: with the base's layers, empty gaps that stay empty fall from 0.87 to 0.65 and repetition recall rises from 0.16 to 0.55, so recall of the insertion types depends on the insertion rate in these variants and is not a clean accuracy measure; the probes are the better readout for the restorer.

Fresh linear probes on the final layer of the variants (AUC):

| Tagger encoder | REPETITION | REPAIR | FALSE_START | any reparandum |
|---|---|---|---|---|
| fine-tuned | 0.957 | 0.928 | 0.978 | 0.957 |
| attention of layers 10–11 → base | 0.960 | 0.916 | 0.972 | 0.952 |
| layers 10–11 → base | 0.957 | 0.896 | 0.968 | 0.948 |
| layers 10–11 → the restorer's | 0.959 | 0.901 | 0.968 | 0.952 |
| base encoder | 0.817 | 0.677 | 0.756 | 0.736 |

| Restorer encoder | insertion (any) | hesitation | repetition |
|---|---|---|---|
| fine-tuned | 0.757 | 0.753 | 0.652 |
| attention of layers 10–11 → base | 0.753 | 0.728 | 0.659 |
| layers 10–11 → base | 0.744 | 0.725 | 0.646 |
| layers 10–11 → the tagger's | 0.739 | 0.722 | 0.655 |
| base encoder | 0.715 | 0.674 | 0.587 |

The information stays linearly available after the top two layers are replaced (a drop of at most 0.03), even by the other model's layers, and stays well above the base encoder. Prediction (2) holds.

**Probes by layer** (AUC, fine-tuned encoder on its own tasks):

| Tagger encoder | L4 | L6 | L8 | L9 | L10 | L11 | L12 |
|---|---|---|---|---|---|---|---|
| FALSE_START | 0.78 | 0.85 | 0.95 | 0.96 | 0.97 | 0.97 | 0.98 |
| REPAIR | 0.84 | 0.90 | 0.91 | 0.92 | 0.90 | 0.89 | 0.93 |
| REPETITION | 0.93 | 0.95 | 0.95 | 0.94 | 0.95 | 0.95 | 0.96 |
| any reparandum | 0.84 | 0.89 | 0.95 | 0.94 | 0.94 | 0.95 | 0.96 |

| Restorer encoder | L4 | L6 | L8 | L9 | L10 | L11 | L12 |
|---|---|---|---|---|---|---|---|
| insertion (any) | 0.72 | 0.74 | 0.77 | 0.76 | 0.76 | 0.75 | 0.76 |
| hesitation | 0.70 | 0.73 | 0.75 | 0.75 | 0.74 | 0.76 | 0.75 |
| repetition | 0.62 | 0.65 | 0.56 | 0.63 | 0.67 | 0.65 | 0.65 |

* The tagger's task information is formed by layers 6–8 and gains at most 0.02 afterwards for false start; the restorer's peaks at layers 8–9, matching the mid-layer heads of Q3.
* The base encoder has similar information early (repetition 0.88 at L4, repair 0.81 at L6) but **loses it with depth** (repetition 0.82, repair 0.68 at L12). The fine-tuned tagger keeps or raises it through the top layers (+0.14 and +0.25 over the base at L12).
* The restorer's encoder, probed on the tagger tasks, stays at the base's level (repetition 0.83, false start 0.76 at L12): it did not pick up reparandum features. The tagger's encoder, probed on the restorer tasks, is also at the base's level.

**Verdict.** Partly supported. The task information is available from layers 6–9, the top layers add little to it, the restorer's top-layer heads are not needed and its top layers can be swapped without losing probe information. Not supported for the tagger: its trained head still works when the base's top layers are put back, and its false-start (and some repair) computation uses layers 10–11 (removing the 24 heads costs 0.46; the restorer's layers do not provide it). The top-layer change is therefore not a generic format adapter shared by both models. A fine-tuned top that mainly *keeps* the information, which the base's top layers would otherwise lose, is consistent with the layer-wise probes but was not tested directly.

### 7. Which layer 10–11 heads carry the tagger's cue computation? (Q4c)

Finding 6 left open which of the 24 heads of layers 10–11 carry the tagger's false-start computation, and whether they are the heads whose attention changed most. Patching on the Q2b single-cue pairs answers this.

**Single heads** (noising effect at the reparandum words; effects at the cue word are 0.000 for every head of layers 10–11):

| Cue | Top heads (noising effect; attention from the reparandum to the cue) |
|---|---|
| false start, partial word | L11H2 0.069 (0.92), L11H3 0.034 (0.36), L11H4 0.027 (0.88), L11H8 0.020 (0.01), L10H2 0.017 (0.63) |
| false start, restart word | L11H2 0.086 (0.00), L11H3 0.048 (0.00), L11H4 0.046 (0.00), L11H8 0.029 (0.00), L10H2 0.025 (0.01) |
| repair, cue replaced | L11H8 0.051 (0.00), L11H2 0.035 (0.26), L11H3 0.017, L10H0 0.012 |
| repetition, copy broken | L11H8 0.036 (0.01), L11H2 0.022, L11H3 0.021, L10H0 0.012 |

* Layer 11 dominates, and most layer 10 heads have effects near zero. The heads that attend heavily to the partial word (L11H2, L11H4, and less L10H2 and L11H3) read it directly. L11H8, which attends to the cue hardly at all, is the top head for repetition and repair, so it reads out the decision (it is also a Q1 head).
* For the restart-word cue, the same heads have a larger effect than for the partial word but almost no attention to the clause starter. They read the partial word, into which the starter's information has been written. This supports the relay reading of Q2b.
* The mean noising effect of the ten most-changed heads is 2.5 times that of the other 14 (0.013 against 0.005 for the partial word; 0.018 against 0.007 for the restart word), but this comes from four of them (L11H2, L11H4, L11H8, L11H5). L11H3 and L10H2 matter and are not on the most-changed list.

**Head groups patched together at the reparandum words** (false start; first number partial word replaced, second restart word replaced; intervals in `groups_noi.csv` and `groups_den.csv`):

| Group | Destroyed (noising) | Restored (denoising) |
|---|---|---|
| L11H2 | 0.07 / 0.09 | 0.18 / 0.17 |
| L11H2 + L11H4 | 0.12 / 0.15 | 0.31 / 0.30 |
| L11H2, H3, H4 | 0.17 / 0.21 | 0.39 / 0.39 |
| L11H2, H3, H4, H8 | 0.20 / 0.26 | 0.42 / 0.43 |
| all of layer 11 | 0.23 / 0.29 | 0.46 / 0.48 |
| all of layer 10 | 0.04 / 0.05 | 0.08 / 0.09 |
| all 24 heads of layers 10–11 | 0.29 / 0.33 | 0.52 / 0.53 |
| the ten most-changed heads of layers 10–11 | 0.17 / 0.21 | 0.38 / 0.38 |
| random 4 heads of layers 10–11 | 0.04 / 0.05 | 0.09 / 0.10 |
| random 12 heads of layers 10–11 | 0.14 / 0.17 | 0.31 / 0.31 |
| random 24 heads of layers 0–9 | 0.08 / 0.10 | 0.16 / 0.18 |
| all heads of layers 6–9 (48) | 0.81 / 0.70 | 0.86 / 0.80 |
| all heads of layers 0–5 (72) | −0.01 / 0.01 | 0.02 / 0.02 |

* The four layer-11 heads do about five times what four random heads of layers 10–11 do. The 24 heads of layers 10–11 do about 3.4 times what 24 random heads of layers 0–9 do, and carry a third to a half of the false-start cue effect; layers 6–9 carry most of the rest (the figures for different groups overlap and are not additive).
* All of layer 10 does what four random heads do (0.04 against 0.04), although six of the ten most-changed heads are in layer 10. The change in layer 10 is not used for these cues.
* For false start the joint effect exceeds the sum of the single effects (for the four layer-11 heads 0.203 against 0.150 for the partial word; all 24 heads 0.285 against 0.204), so the heads cooperate. For repetition and repair the joint effect is about the sum.
* The layer 10–11 heads are not special for repetition or repair. For repetition the 24 heads destroy 0.125 (random 24 earlier heads: 0.173); the effect is mostly in layers 0–5 (0.91 destroyed). For repair the 24 heads destroy 0.165 (random earlier heads 0.170); the effect is mostly in layers 6–9 (0.89 destroyed).
* Patching the 24 heads at the cue word gives about 0 (0.014 at most), so they act at the reparandum words.

**Verdict.** The tagger-specific part of the top layers is a small group of layer 11 heads (L11H2, L11H3, L11H4, L11H8, with L10H2) that read the partial word at the reparandum words for the false-start rule. This is what the restorer's top layers lack (Finding 6). It is not the same as the set of heads whose attention changed most: layer 10 carries about nothing for these cues. The remaining top-layer attention change may be generic reshaping, or may serve other classes; this was not tested. (Finding 8 shows that the four heads are not by themselves what makes the restorer's layers unable to replace the tagger's.)

### 8. Do four layer-11 heads explain why the restorer's top layers cannot replace the tagger's? (Q4d)

Finding 6 showed that the tagger with the restorer's layers 10–11 loses false start (0.65 to 0.20; replicated here: drop 0.45 [0.36, 0.56]; repair drop 0.12 [0.06, 0.19]; other classes within 0.02). Q4c found that the false-start cue signal sits mostly in L11H2, L11H3, L11H4 and L11H8. The four heads were swapped between the models.

**Restorer's heads put into the tagger** (false-start recall drop, 95% interval; fillers, repetition and partial words stay within 0.01; repair at most 0.02):

| Put in | Drop |
|---|---|
| the four heads (L11H2, H3, H4, H8) | 0.07 [0.03, 0.11] |
| 4 random heads of layers 10–11 (mean of 10) | 0.03 [0.01, 0.05] |
| the other 8 heads of layer 11 | 0.03 [0.01, 0.05] |
| all 12 heads of layer 11 | 0.11 [0.06, 0.16] |
| all 12 heads of layer 10 | 0.07 [0.03, 0.12] |
| the four heads, query and key only | 0.04 [0.01, 0.09] |
| the four heads, value and output only | 0.03 [0.01, 0.05] |

**Rescue: the tagger's heads put back into the tagger with the restorer's layers 10–11** (false-start drop remaining; the broken variant is 0.45):

| Put back | Drop remaining | Share of the loss recovered |
|---|---|---|
| the four heads | 0.29 [0.20, 0.40] | 36% |
| 4 random heads of layers 10–11 (mean of 10) | 0.39 [0.30, 0.48] | 13% |
| all 12 heads of layer 11 | 0.22 [0.14, 0.31] | 51% |
| all 24 attention heads of layers 10–11 | 0.07 [0.03, 0.12] | 84% |
| the four heads, query and key only | 0.39 [0.31, 0.49] | 13% |
| the four heads, value and output only | 0.37 [0.28, 0.47] | 18% |

For repair, the loss (0.12) is hardly recovered by any of these (0.10 with the four heads, 0.07 with all of layer 11, 0.08 with all 24 attention heads), so it comes more from the restorer's feed-forward or layer-norm parts.

**The reverse (restorer, converted windows; baseline recalls 0.06–0.16).** The tagger's four heads put into the restorer change nothing beyond random heads (hesitation 0.01, discourse marker −0.01, repetition −0.01, empty gaps staying empty 0.01; four random tagger heads give the same). The tagger's whole layers 10–11 put in cost hesitation recall 0.05 [0.02, 0.10] and raise repetition recall by 0.07 [0.03, 0.12]; putting the restorer's four heads back changes neither (0.04 and −0.06).

**Verdict.** The four heads are the main readers of the cue (Finding 7) but not the explanation of the loss.

* Replacing them alone reproduces about 16% of the loss and restoring them recovers about 36% (against 13% for four random heads), so they matter more than random heads, but far from fully.
* Putting back all 24 attention heads recovers about 84% (0.07 remains). I first read this as the loss being mainly attention, with the feed-forward and layer-norm parts a small contributor. Finding 9 corrects that reading: swapping only the restorer's attention into the tagger costs 0.19, not 0.38, so the loss depends on the restorer's attention and its other parts acting together.
* Layer 11 gives 51% of the recovery, and layer 10 adds about 0.15 beyond that, although in the Q4c patching layer 10 carried almost none of the cue-specific signal. I suggested that layer 10 might supply the representations that the layer 11 heads expect; Finding 9 tests this and does not support it.
* The attention pattern (query, key) and the carried content (value, output) of the four heads must come back together (13% and 18% separately, 36% together).
* The tagger's four heads are inert in the restorer, consistent with the transfer result of Finding 5.

### 9. Function or compatibility: what does layer 10 do? (Q4e)

Finding 8 left two views of layer 10: in the Q4c patching it carried almost none of the cue-specific signal, but swapping it cost as much as the four layer 11 heads, and putting its heads back recovered 0.15 beyond layer 11. The proposed reading was that layer 10 supplies representations in the format the layer 11 heads expect. Three tests on the tagger (false-start recall 0.65, 360 snippets) separate function from format. Mean-ablation removes input-specific information but keeps a typical format; a donor swap changes the format and keeps whatever function the donor has.

**Mean-ablation** (false-start recall drop, 95% interval; repair: layer 10 0.01, layer 11 0.10; fillers, repetition and partial words within 0.01):

| Ablated | Drop |
|---|---|
| all 12 heads of layer 10 | 0.08 [0.04, 0.13] |
| all 12 heads of layer 11 | 0.40 [0.31, 0.50] |
| all 24 heads of layers 10–11 | 0.46 [0.36, 0.57] |
| 12 random heads anywhere (mean of 10) | 0.05 [0.02, 0.08] |
| 24 random heads anywhere (mean of 10) | 0.15 [0.11, 0.21] |

**Donor swaps of the attention heads (false-start drop):**

| Swapped | From the restorer | From the base |
|---|---|---|
| layer 10 | 0.07 [0.03, 0.12] | 0.07 [0.03, 0.11] |
| layer 11 | 0.11 [0.06, 0.16] | 0.11 [0.06, 0.16] |
| layers 10 and 11 | 0.19 [0.13, 0.25] | 0.17 [0.12, 0.23] |
| sum of the singles | 0.18 | 0.18 |
| interaction (both − 10 − 11) | +0.01 [−0.05, 0.06] | −0.01 [−0.06, 0.05] |

For repair the swaps cost at most 0.03 from the restorer (layer 10 0.01, layer 11 0.02) and nothing measurable from the base.

**Pattern against content** (swap of query and key / of value and output, false-start drop):

| Swapped | From the restorer | From the base |
|---|---|---|
| layer 10 | 0.05 / 0.03 | 0.06 / 0.03 |
| layers 10 and 11 | 0.08 / 0.10 | 0.11 / 0.07 |

(the whole-attention swaps are 0.07 and 0.19 for the restorer, 0.07 and 0.17 for the base: the halves add up.)

* **Layer 10 has a small input-specific function and no format-only role.** Mean-ablating it costs 0.08, about what swapping it costs (0.07) and what 12 random heads cost (0.05; the intervals overlap). The swap cost is explained by lost function; nothing beyond that is needed.
* **Layer 11 carries the function, but it is largely replaceable.** Ablating its heads costs 0.40, but putting in the heads of the restorer or of the untrained base costs only 0.11. Pretrained-style attention in that layer restores most of what ablation removes, and the tagger-specific tuning adds about 0.11. The restorer's attention is no better than the base's for this (0.19 and 0.17 for both layers).
* **The two layers do not depend on each other's format.** The interaction is zero: both layers swapped together cost the sum of the singles. Pattern (query and key) and content (value and output) also add up in the swaps. In the Q4d rescue they did not (13% and 18% separately, 36% together); recall is a thresholded measure, so additivity depends on how close the model is to the threshold, and a logit-gap measure would be needed to say more.
* **Where the large loss comes from.** The restorer's complete layers 10–11 cost 0.45, but swapping only the attention heads costs 0.19, and the Q4d rescue (the tagger's attention back in the restorer's layers) leaves 0.07, which is the loss of the restorer's feed-forward, layer-norm and output-bias parts in the tagger's attention. Together 0.19 and 0.07 are well short of 0.45. Mixed combinations lose less than the pure restorer layers, so the loss is not a mismatch between parts of different origin: the restorer's attention and its other parts jointly push the representation somewhere the tagger's head cannot read, even though each alone is partly tolerated. This conclusion combines numbers from Q4d and Q4e (same models and snippets); the 0.07 for the non-attention parts was not measured as a separate swap.

## Interpretation

1. **Different jobs, different directions.** Both encoders took small steps from the same start, in nearly orthogonal directions, and ended up with very different top layers (CKA 0.24 between them at the last layer). The small shared component is mostly layer-norm adaptation, which fits a common adjustment to conversational text.
2. **Change in the middle layers marks the heads that do the work.** Heads with large weight change are mostly those that matter for the model's task. The model-specific lists do not coincide, and the weight changes in the other model's important heads are at chance. The shared ranking of per-head weight change across the two models (Spearman 0.78) probably reflects structure of the pretrained heads, not the task.
3. **The top layers changed most in function, but the task is mostly built below them.** Layers 10–11 changed their attention most in both models and partly in the same heads (four of the ten most-changed heads are shared); the causally important heads are mostly in layers 5–9 (tagger up to 11). Q4b tested whether this is a generic adaptation to the new head: the task information is already available from layers 6–9 and survives replacing the top layers, and the restorer's top-layer heads are not needed (supporting the idea); but for the tagger, the trained head still works with the base's top layers and false start (and some repair) uses the layer 10–11 heads, which the restorer's layers cannot replace (against it). The change is a mix: partly generic reshaping, partly tagger-specific content for the cue-reading classes, consistent with the late cue-reading heads of Q2b. Q4c locates the tagger-specific part: four heads of layer 11 (L11H2, L11H3, L11H4, L11H8) that read the partial word carry about a quarter of the false-start cue effect (about 0.2–0.26 destroyed, 0.42 restored), and layers 10–11 together about a third to a half; layer 10, where most of the attention change is, contributes about as much as random heads. So the attention change in the top layers is much larger than the part of it that does this work. Q4d qualifies this: the four heads alone explain only a small part of why the restorer's layers cannot replace the tagger's. That loss is mostly attention, spread over both layers, and the heads work as a set with their layer 10 partners (swapping all 24 attention heads back recovers about 84%, the four heads 36%), so the tagger-specific content of the top layers is a small circuit of cooperating heads, not four independent ones. Q4e (Finding 9) corrects the reading of layer 10: it has only a small input-specific function and no format-only role (ablating and swapping it cost about the same), the two layers combine additively, and the large loss of the restorer's complete layers comes from the interplay between its attention and its other parts, not from a mismatch between layers.
4. **Model-specific mechanisms.** Combined with the earlier head sets (tagger: copy and cue heads reading the reparandum; restorer: shared mid-layer insertion heads), the transfer test shows two separate head-level solutions on top of one pretrained network. The single partial exception (repair) is not understood.

## Limits

* **One training run per model**, with different epochs (2 and 3) and head sizes, so some of the differences between the models may reflect the training, not the task.
* **Weight and attention change do not measure functional change**; small changes can matter and large changes can be irrelevant. CKA and attention divergence were computed on spot-check snippets only (3,500 positions for CKA), which are skewed toward disfluent contexts.
* **The importance tests rely on hard-coded head lists** from earlier questions (15 heads each); the choice of 15 and the selection on other data affect the percentiles. Eight tests without correction.
* **Part E restorer data** are my converted windows (no turn boundaries, recall 0.06–0.15), so only the hesitation drop is clearly distinguishable from random. The Q3 re-run (`reports/interp_q3_restorer.md`) showed that these windows understate the restorer: with the real test windows the restorer's recall is much higher (backchannel 0.53 against 0.03), and the utterance start carries most of the insertions. The restorer-side numbers of Q4b, Q4d and Q4e have not been recomputed on those windows. The ablation means for the restorer come from windows and cleaned snippets, for the tagger from verbatim snippets.
* **The layer-matched control** was computed offline from the saved arrays; the notebook cell that now computes it has not been run on Colab.
* **Q4b probes** are ridge probes with one fixed regularisation, 4 folds and no confidence intervals, on about 150–200 positive words per tagger class and 600–1,000 positive gaps for the restorer tasks, so differences of 0.01–0.03 AUC are within noise. They show what is linearly available, not what the model uses. The replaced layers sit among fine-tuned layers, so a mismatch between layers can also lower a probe.
* **Q4b restorer ablation and readout.** Baseline recalls are low (0.06–0.16) and the restorer windows have no turn boundaries; recall of the insertion types in the reverted variants moves with the insertion rate. The tagger's ablation intervals are bootstrap intervals over snippets.
* **Q4c** uses the tagger's Q2b pairs: 17 repair pairs flip, replacing `uh` by `yeah` leaves a word between the reparandum and the restart, and only pairs where the cue matters are used. Group effects are shares of a large logit gap averaged over the reparandum words; the head groups of layer 11 were chosen from single-head effects in earlier work and from the same pairs, so singles may overstate them. The "random 4 / 12 heads of layers 10–11" controls can contain the key layer 11 heads, so the fair control for the 24-head group is the 24 random heads of layers 0–9. Run on CPU, not on Colab (see Notebooks); the intervals are bootstrap intervals over pairs of a single model.
* **Q4d** swaps heads among components adapted to their original partners, so a drop can also reflect incompatibility and not a lost function; this matters most for the layer 10 result. The attention output bias, layer norms and feed-forward layers are not swapped, and heads are swapped at all positions and for all inputs, unlike the cue-specific patching of Q4c. Random controls are 10 draws; differences of a few points between swap rows lie within overlapping intervals. The restorer side has low baseline recalls (0.06–0.16) and uses my converted windows. One tagger and one restorer, spot-check snippets.
* **Q4e** uses false-start and repair recall from about 150 gold words each, so effects of a few points are within the intervals; the mean-ablation cost of layer 10 (0.08) overlaps that of 12 random heads (0.05). Swapping and mean-ablating do not decompose function and format cleanly (a swap can also lose function, mean-ablation can also disturb format), so the logic is a comparison of the two costs. The conclusion about the attention and non-attention parts combines Q4d and Q4e numbers. Recall is thresholded, so additivity statements depend on distance to the decision threshold. One tagger, one restorer, spot-check snippets that may have been seen in training.
* **Partly done since:** the frozen-BERT tagger control is in `reports/interp_q5_frozen_tagger.md`. It shows that fine-tuning added the rule-following, the filler tolerance and the distributed head effect, and that the early copy heads (L2H0, L2H9) and four layer-11 heads (L11H4, L11H8 and others) are already informative in the pretrained encoder. The Q4 reading of "fine-tuning keeps what the base loses" is therefore partly supported for the early copy heads. **Not done:** a comparison with a model fine-tuned on an unrelated task; it would need new training, which is outside this study.
* Possible overlap of the snippets with the training data; rule-derived labels.

## Suggested next steps

* **Swap the feed-forward and layer-norm parts of layers 10–11 directly** (alone and together with the restorer's attention), instead of inferring their 0.07 from the rescue, to confirm the synergy between the restorer's attention and its other parts (Finding 9) and to locate it in the feed-forward layers, the layer norms or the output bias; also for the repair loss that attention does not recover.
* **Repeat the swap tests with a logit-gap measure** instead of thresholded recall, to say whether the additivity of the swap effects and the non-additivity in the rescue are real or an effect of the decision threshold.
* **Does layer 10 serve other classes?** Ablate or patch layer 10 heads for the filler and partial-word classes, where Q4b found no effect from the layer 10–11 heads, and on other cues, to decide whether the remaining attention change is generic or used elsewhere.
* **Position-specific patching at the partial word** to test directly that the clause starter's information is written into it in the layers below, as the relay reading proposes.
* **Test the "fine-tuning keeps what the base loses" reading**: compare per-layer probes of the base and the fine-tuned models (existing checkpoints only).
* **Repair dent**: why do the restorer's heads reduce the tagger's repair recall?
* **Check the same transfer test at head-pair level**: patch single heads from one model into the other at the same index.
* Re-run part E (and the restorer sides of Q4b, Q4d, Q4e) with the real test windows `interp/restorer_eval_test.jsonl.gz`, which include utterance boundaries (see the Q3 report); this is open.
* Per-layer probes of the frozen tagger's inputs against the fine-tuned tagger (the Q5 follow-up) would test the matched-stage comparison above.
