# Tasks 16 and 27: the human comparison and H3C

Job 3 on 2026-12-23 (4852 Qwen3.8-27B, 4853 Gemma-4-31B), run at `prereg-v2` with the code unchanged. This was the first reading of the 452 human-comparison problems. Rules: [`PREREGISTRATION.md`](../PREREGISTRATION.md), Amendments 1-3. Numbers: `results/local/<model>/human_comparison.json` and `steer_human.json`. Attitude = P(ambiguous option) - P(same choice under a uniform prior), in points; negative = aversion.

## Amendment 1: more averse than humans, on both benchmarks

| | choices13k (452) | CPC18 (40, not blind) |
|---|---|---|
| Humans | +1.1 [0.0, 2.1] | -7.1 [-11.2, -3.1] |
| Qwen3.8-27B, direct | -17.8 [-19.0, -16.7] | -21.6 [-26.0, -17.3] |
| Gemma-4-31B, direct | -18.4 [-21.1, -15.6] | -19.5 [-26.9, -12.5] |
| Qwen3.8-27B, measured the human way | -14.3 [-15.3, -13.3] | — |
| Gemma-4-31B, measured the human way | -15.1 [-17.8, -12.3] | — |

- **Verdict: "more averse than humans"** in Qwen (confirmatory). Gemma agrees, so the claim is general under the registered rule.
- **The parity check failed in both models.** The indirect measure is weaker than the direct one by 3.5 [2.3, 4.7] points (Qwen) and 3.3 [1.2, 5.5] (Gemma). As registered, the comparison was repeated with the indirect measure. It gives the same verdict, so the conclusion stands. About 3 points of the raw model-human difference on choices13k come from how humans have to be measured.

## H3C-A (confirmatory): not supported

Partial Spearman between the projection gap and the human residual, controlling for the number of outcomes and the token difference (predicted negative):

| | Qwen3.8-27B | Gemma-4-31B |
|---|---|---|
| **Registered test** | **-0.02, p = .34** | **+0.03, p = .76** |
| Noise-corrected | -0.03 | +0.05 |
| Without controls | -0.13, p = .003 | -0.01, p = .44 |
| Model's behavioral gap instead | -0.14, p = .002 | -0.01, p = .42 |
| Also controlling for behavior | -0.05, p = .14 | +0.03, p = .76 |

- The direction does not track which problems people treat as more ambiguous. The test could detect r of about 0.19 after noise correction, so a weaker link cannot be excluded.
- Qwen's raw correlation disappears once prompt form is controlled for.
- The behavioral-gap correlation in Qwen has the **opposite of a human-like sign**: more model avoidance goes with less human avoidance. It carries no registered decision (its one-sided p was set up for the projection gap, where negative was predicted), and Gemma does not show it.

## H3C-C (secondary): steering toward the human value

- **Qwen: "monotonic, reaches it on one".** Attitudes fall steadily with alpha on both benchmarks. At alpha = -2 CPC18 reaches -6.9 [-11.9, -1.9] (humans -7.1), while choices13k gets to -3.1 [-4.2, -2.0], short of +1.1. Every alpha was surgical.
- **Caveat:** this uses the registered reference, the *unsteered* uniform answer. Steering also raises the uniform twins. Against the equally steered uniform answer the gap at alpha = -2 is still -10.5 (CPC18) and -7.7 (choices13k).
- **Gemma: "not monotonic".** Monotonic on choices13k (-18.3 to -15.1), not on CPC18 (rho = -0.61), and never near the human value.
- Neither reading recorded before the run (adjacent alphas, equal-EV twins) affects a verdict: every alpha was surgical and no higher-EV drop came near 10 points.
