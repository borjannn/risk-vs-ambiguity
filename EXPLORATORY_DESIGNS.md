# Designs of the remaining exploratory analyses

Written 2026-12-23, after every mechanistic result of tasks 14-29 was known and before any model result on the 452 human-comparison problems had been read (job 3 had not run). Everything here is **exploratory**. Nothing here changes a registered test, direction, layer or rule in [`PREREGISTRATION.md`](PREREGISTRATION.md).

**Blinding.** The local records and the activation caches contain the 452 problems. Every analysis below filters to `problem_sets()["analysis"]` by problem ID before computing anything.

## Task 20: behavior-aligned direction (adapted from Zhu, Yan & Griffiths)

An adaptation, not a replication: they regress an elicited behavioral measure of risk on activations with Lasso.

- **Target:** each problem's ambiguity gap in logits (ambiguous - uniform twin, averaged over orders). Not the raw choice logit, which would yield a general "choose B" direction.
- **Predictor:** the difference in residual activations between the same two prompts (averaged over orders).
- **Fit:** Lasso on the 980 fit problems, penalty chosen by cross-validation inside the fit split. Ridge is reported as a stability check.
- **Layer:** the highest closure on the select split among the candidate layers of job 2, chosen separately for this method. The result at the job 2 layer is reported too.
- **Test:** the interventions of job 2 on the confirm split, with steering perturbations matched in norm to the diff-of-means steering. Closure, shift of the uniform twins and higher-EV share are reported together; closure without specificity does not count in the method's favor.
- **Direction comparison:** cosine with diff-of-means, read against a ceiling (two half-split fits of the same method) and a floor (a direction for an unrelated contrast).
- **Rank sweep (same GPU job):** ablation of subspaces of rank 1, 2, 3 and 5, since the plan asks for this before claiming a single direction. The added axes carry no mean gap by construction, so flat closure is **not** evidence that one direction is enough. A rise counts only if it exceeds the control (diff-of-means plus the same number of random axes).
- **Controls and cautions (added after code review, before the job ran):** a random direction with the same steering norm at the same layers. The Lasso fit is centred, so it models variation around the mean gap, and low closure of the mean gap is to be expected. The gap also tracks the baseline attractiveness of the option, so the fit is repeated with the baseline regressed out and the two directions are compared. If the cosine with diff-of-means is near 0, the "towards ambiguity" sign is arbitrary. The mean absolute shift of the uniform twins is reported, because ablation can flatten answers without moving their mean.

## Task 22: how far ambiguous activations lie from p = 0.5

The planned test (are they inside the p = 0.5 distribution?) has a known answer: with an AUC near 1.0 at nearly every layer, any two-sample test rejects. The question becomes how far, not whether.

- **Reference:** uniform twins of two-outcome problems, where the stated probability is 0.5.
- **Distance:** ambiguous to uniform, compared with hedged to uniform (wording changes, probability does not) and with true to uniform as a function of the stated probability.
- **Probability subspace:** fitted on the true twins. Is the ambiguous centroid closer to p = 0.5 than to other probabilities? The H3B caveat applies: this extrapolates to prompts without numbers.
- **Equivalence margin:** separation AUC within 0.4-0.6 along the probability axis.
- **Positive control (added after code review, before the job ran):** the same AUC for true twins at other stated probabilities. A shift unrelated to probability also lands nearest p = 0.5, so "nearest to 0.5" alone is not evidence for a uniform prior; it is read together with the share of the shift inside the subspace.
- **Permutation:** labels swapped within problem, both orders kept together. Length direction removed. Benjamini-Hochberg over layers.

## Task 28: loss framing

- **Frames, by Option B's outcomes:** gain (none negative), loss (none positive), mixed (both signs).
- **Behavior:** the ambiguity gap per frame on all analysis problems, in points and logits, with the baseline P(uniform), because a low baseline leaves less room for avoidance.
- **Seen already:** the plan review computed the behavioral gaps by frame, so that part is not blind (Qwen: gain -18.2, mixed -19.7, loss -8.7 points).
- **Closure:** only 35 of the 98 loss problems are in the confirm split. Directions are therefore cross-fitted over folds at the fixed job 2 layer, so that every loss problem is scored out of fold. The raw shift is reported beside the ratio.
- **Baseline matching (behavior):** each loss problem against gain problems within 0.5 SD of its baseline logit.
- CPC18 is excluded (one loss game).

## Task 17: Centaur-style model (Minitaur-8B)

- **Contamination:** Psych-101 contains choices13k and CPC18, ambiguous trials included, and its held-out split is by participant, not by problem. The result can only answer "does fitting to human choices on these problems change the aversion?", never generalisation.
- **Comparison:** Minitaur-8B against the Llama-3.1-8B **base** model it was tuned from, with Llama-3.1-8B-Instruct as a third reference, all on one identical plain prompt with an explicit BOS token.
- **Not run on the 452 human comparison:** a match there would be recall of training data.

## Task 30: multiple comparisons in the layer sweeps

Benjamini-Hochberg at q = .05, as fixed in the pre-registration, for the per-layer problem-level link (projection gap vs. logit gap) and the select-split closures. The confirmatory tests use one layer chosen by rule and need no correction. Code: [`scripts/fdr_sweeps.py`](scripts/fdr_sweeps.py).
