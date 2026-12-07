# What the general plan says about our topic

Source: `Mechanistic Interpretability of LLMs - Topics - General Plan.csv` (added 2026-11-09). This keeps only the rows for **Risk vs. Ambiguity Dissociation in LLMs**. Rows that belong only to the RL mode-collapse project or the personality project are left out. Where our own Task 1–3 results have since corrected the plan, the correction is given in a note.

## 1. Topic

**Dissociating Risk from Ambiguity in Large Language Models: Evidence for a Genuine Ambiguity-Aversion Mechanism versus a Uniform-Prior Default**
Team: Andrej Petkovski, Borjan Dimeski.

What the plan says:

- Behavioral economics treats **risk** (probabilities known) and **ambiguity** (probabilities unknown or vague) as two different things. The Ellsberg paradox shows that people prefer a known 50/50 bet over an unknown bet with the same EV.
- choices13k and CPC18 both contain ambiguity trials, but almost every paper that uses LLMs as cognitive models tests risky choice only. Peterson et al. (2021) remove the ambiguous trials in their own preprocessing, which the plan calls the clearest sign that the gap is real.
- The project asks whether the model has a separate direction for ambiguous choices (H3A), or assumes a uniform prior and treats the missing probability as noise (H3B).
- Positioning: Zhu, Yan & Griffiths (arXiv:2505.11615) already extract risk steering vectors and report that their alignment method beats contrastive extraction, so **our diff-of-means pipeline is the baseline, not the state of the art**.
- How it differs from the other two topics: it is the cheapest and fastest route to a clear answer, but it only works if the ambiguity subset is large enough.
  > Note: Task 1 counted 2,513 ambiguous problems in choices13k and 40 of 270 games in CPC18. The plan's "210 problems in total" counts only the CPC18 calibration set.

Shared rules that apply to all three topics, including ours:

- Extract a candidate direction from contrastive activations, test it causally (ablation or patching), and report positive and null results.
- A null result counts only if the thresholds were written down before the first causal test.
- Test a low-dimensional subspace before claiming a single direction (refusal work has moved from "one direction" to "a cone or subspace").

## 2. Hypotheses and decision rules

| ID | Hypothesis | Test and decision rule | If it fails |
|---|---|---|---|
| H3A | The model uses a separate direction for ambiguous choices. | Diff-of-means between risk and ambiguity trials matched on EV, then ablate and measure the shift toward the pure-EV prediction. Rule: held-out AUC ≥ 0.75 AND ablation closes at least a third of the ambiguity gap. | No direction survives EV matching: move to H3B. |
| H3B | The model does not represent ambiguity. It assumes a uniform prior and treats the missing probability as noise. | Train a probe to read stated probability on risky trials, then read it on ambiguous trials. Rule: mean readout within 0.05 of 0.5, and no significant separation from matched p = 0.5 risky trials (permutation test). | Readout spread out or away from 0.5, and ambiguous activations outside the p = 0.5 cluster: points back to H3A. |
| H3C | Direction strength predicts how closely the model matches the size of human ambiguity aversion. | Correlate direction strength with distance from the human target. Choose the target first: about 66% ambiguity-averse in two-urn designs, about 27% in single-urn designs. | No relationship: the direction exists but does not set the strength of the aversion. |
| H3D | The direction responds to unknown probability, not to uncertain language in general. | Build the probe set first, with hedged-but-stated probabilities ("about 40%") as distractors. Rule: mean projection at least 2× larger for unknown-probability items. | Equal response: it is a hedging or vagueness feature. A real finding, but a different paper. |

> Note: Task 2 recommends replacing the H3B permutation test with an equivalence test (TOST), testing H3B against a uniform twin of each problem, and moving H3C to the item level. These changes still need to go into the pre-registration (Task 5).

## 3. Methods that apply to us

| Method | What the plan says it shows | Pitfall the plan flags |
|---|---|---|
| Diff-of-means | Candidate direction separating two conditions; run at every layer. | Choosing the contrast is the experiment. Picking the best layer afterwards overstates the result. |
| Linear probe | Whether the information is linearly readable. | Readable is not the same as used. Needs a shuffled-label control task. |
| Behavioral-to-neural alignment (self-alignment, Lasso) | Direction aligned to a behavioral measure (MCMC or certainty equivalents). Named as **the main alternative pipeline for our topic**. | Already reported to beat contrastive extraction in this domain. Running both separates a baseline result from a current one. |
| Low-rank subspace search | Whether rank k beats rank 1. | If rank 3 clearly wins, the main claim changes. |
| Directional ablation | Necessity. Sweep layers and ablation weight. | One layer vs. all layers give different answers. Always add a capability check. |
| Activation steering with a coefficient sweep | Sufficiency and graded control. | Fragile out of distribution and sensitive to prompt format. Report ID and OOD separately. |
| Activation patching (optional) | Layer × position heatmap. | Metric and corruption method change the conclusion; fix both in advance. |
| Distributed alignment search (fallback) | Mechanism as a rotated subspace. | Only if the behavior is causal but diff-of-means finds nothing. |
| SAE features (optional) | Named features; Gemma Scope covers every Gemma-2 layer. | SAE steering often works worse than diff-of-means. SAEs to interpret, diff-of-means to control. |
| Confound matching (EV, length) | That the contrast isolates ambiguity. Publish a balance table. | The most likely failure: a direction that is really EV or length. |
| Specificity probe set | That the direction encodes the concept, not a surface cue. | Build it before extracting the direction. |
| Within-method ceiling and across-construct floor | Makes a raw cosine meaningful. | Without them "cos = 0.5" says nothing. |
| Capability checks | MMLU subset, held-out perplexity, format compliance. | Report them even when they show no effect. |
| Bootstrap CIs, permutation tests, FDR across layers | Calibrated uncertainty. | Correct across layers and show the uncorrected sweep too. |
| Power analysis | **The scoping gate for our topic.** | An underpowered null on ambiguity tells us nothing. |
| Second model family | Not a quirk of one checkpoint. | Plan it from the start. |
| Pre-registration | Credibility of the null results. | Thresholds must be set before the causal tests. |

Not ours: path/attribution patching, checkpoint tracking, crosscoder model diffing, the 5×5 interference matrix and the text-scorer battery.

## 4. Literature the plan lists for our topic

**Named directly for our topic**

| Paper | Why the plan lists it |
|---|---|
| Zhu, Yan & Griffiths (2025), Steering risk preferences in LLMs by aligning behavioral and neural representations, arXiv:2505.11615 | "The closest work". Builds risk steering vectors by aligning MCMC-elicited behavioral representations with activations; beats a contrastive baseline. Implement as the comparison method. |
| Peterson, Bourgin, Agrawal, Reichman & Griffiths (2021), *Science* 372:1209–1214 | Source of choices13k. Their preprocessing removes ambiguous trials, leaving 9,831 risky tasks. |
| Erev, Ert, Plonsky, Cohen & Cohen (2017), From anomalies to forecasts, *Psych. Review* 124:369–409 | The design behind CPC15/CPC18, covering risk, ambiguity and decisions from experience. |
| Plonsky, Apel, Erev, Ert & Tennenholtz (2018), CPC18 release (zenodo 2571510) | The designed ambiguity condition. |
| Thomas et al. (2024), Modelling dataset bias in machine-learned theories of economic decision-making, *Nature Human Behaviour* | Warning not to read results on choices13k as results about human decision-making in general. |
| Binz et al. (2025), Centaur, *Nature* 644:1002–1009 | The strongest LLM-as-cognitive-model claim; also claims the internals become more human-like, which our probes can test. |
| Xie & Zhu (2025), Centaur may have learned a shortcut | The shortcut critique of Centaur. |
| Ellsberg (1961), Risk, ambiguity, and the Savage axioms, *QJE* 75:643–669 | The original paradox and the definition we test. |
| "Chew, Ratchford & Sagi, as summarised in Trautmann & Van der Kuijlen" (2013/2016) | Target effect sizes: about 66% averse across 10 two-urn studies, about 27% across 7 single-urn studies. |
| "Trautmann & Van der Kuijlen" (2016), Ambiguity attitudes, framing, and consistency, *Theory and Decision* | Ambiguity aversion changes with framing and weakens or reverses for losses. |
| Trautmann & Wakker; Epstein & Schneider (2015/2010), surveys of ambiguity attitudes | Standard measures: matching probabilities, ambiguity premia, source functions. |
| Kahneman & Tversky (1979), Prospect theory, *Econometrica* | We need a stated reference model (EV, CPT or BEAST) for the "pure-EV prediction". |

> Notes from our earlier checks (PROJECT_PLAN.md, section 6): the *Theory and Decision* 2016 link is actually **Voorhoeve, Binmore, Stefansson & Stewart**, not Trautmann & van de Kuilen, and it finds that aversion **survives** a loss frame in its design. The 66% / 27% figures are now traced to Chew, Ratchford & Sagi (2013, Table 1), via Voorhoeve et al. (2016), footnote 6. "Trautmann & Van der Kuijlen (2016)" is Voorhoeve et al.'s citation of Trautmann & van de Kuilen (2015), *Wiley Blackwell Handbook of Judgment and Decision Making*, pp. 89–116.

**Shared method papers that we use**

Arditi et al. (2024) refusal direction · Wollschläger et al. (2025) geometry of refusal · Belrose (2023) diff-in-means · Park, Choe & Veitch (2024) linear representation hypothesis · Marks & Tegmark (2024) geometry of truth · Li et al. (2023) inference-time intervention · Zou et al. (2023) representation engineering · Turner et al. (2023) activation addition · Panickssery et al. (2024) contrastive activation addition · Alain & Bengio (2016) linear probes · Hewitt & Liang (2019) control tasks · Vig et al. (2020) causal mediation · Meng et al. (2022) ROME · Zhang & Nanda (2024) activation patching · Geiger et al. / Wu et al. (2023) DAS · Wu et al. (2025) AxBench · Tan et al. (2024) and Braun et al. (2025) on steering reliability · SAE papers (Bricken et al. 2023, Cunningham et al. 2023, Templeton et al. 2024, Lieberum et al. 2024 Gemma Scope), only if we interpret with SAEs.

**Listed but tangential for us:** Zhu, Xie, Arumugam, Wilson & Griffiths (2025), RL to explain human decisions (anchor paper of the RL project; for us, another risky-choice-only paper).

Not ours: Kirk et al., DeepSeekMath/GRPO, emergent misalignment, persona features, persona vectors, RL tool-use crosscoder, IOI, ACDC, path patching, crosscoders, and all personality papers.

## 5. Data the plan lists for our topic

| Dataset | What the plan says | Our status |
|---|---|---|
| choices13k | Over 13k two-gamble problems, 14,711 participants, aggregate choice rates. Ambiguous trials exist but Peterson et al. drop them. | **Main dataset** (Task 3). 2,513 ambiguous problems, 452 with no-feedback human rates. |
| CPC18 / CPC15 | The only dataset with a designed ambiguity manipulation. Keep the no-feedback block separate. CPC15 is a subset, not an independent test set. | **Replication** of the behavioral and human comparison. 40 ambiguous games of 270, 926 subjects. |
| Psych-101 / Centaur | 160 experiments, 60,092 participants, 10.68M choices; includes choices13k-family gambles, so check overlap. | Comparison subject model, after a contamination check. |
| Synthetic Ellsberg probe set (to build) | 200–500 items: two-urn/single-urn × gain/loss, plus hedged-but-stated distractors. Not validated on humans. | **Supporting** set for H3D (Task 13). |
