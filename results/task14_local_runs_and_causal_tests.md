# Tasks 14–26: local bf16 runs, activation analyses and causal tests

Run on 2026-12-08 on the FINKI A100s. Job 1 ran behavior, the activation cache and the analyses (4245 Qwen, 4246 Gemma); job 2 ran ablation and steering (4247, 4248). Job 2 ran after the pre-registration was frozen (`prereg-v1`, before any activation result existed).

- **Models:** `Qwen/Qwen3.8-27B` @ `37561816e66b`, `google/gemma-4-31B-it` @ `842da3794eaa`, in bf16, with no hub kernels.
- **Prompts:** identical to the hosted run (`v2_chat`); the mean token counts match the API exactly.
- **Raw outputs:** `results/local/<model>/` holds `analysis.json`, `layers.csv` and `causal.json`. The pre-registered verdicts are in `results/local/prereg_outcomes.json` (`scripts/prereg_outcomes.py`). The 13 GB activation caches and per-prompt answers stay on the cluster (`~/vezilka/risk-vs-ambiguity/outputs/`), because the answers include the blind 452 problems.

## Pre-registered outcomes

Decisions are made on Qwen, and Gemma has to agree in sign.

| | Qwen3.8-27B (decides) | Gemma-4-31B (replication) | Verdict |
|---|---|---|---|
| **H3A (a)** held-out AUC, length direction removed, ≥ 0.75 | 1.00 | 1.00 | Passes, but uninformative (see "Caveats") |
| **H3A (b)** mean-ablation closes ≥ ⅓ of the gap (CI lower bound) | **0.61 [0.58, 0.64]** at layer 35 | 0.15 [0.10, 0.20] at layer 39 | **Qwen passes**, Gemma fails |
| H3A capability check (mass ≥ 0.9, higher-EV share drop ≤ 10 pt) | mass 0.99; higher-EV share 0.675 → 0.689 | mass 1.00; 0.786 → 0.785 | Surgical in both |
| **H3A overall** | **Supported** | Not supported | Supported on the primary model, **not general** |
| **H3B** readout of the missing probability in [0.45, 0.55] | 0.74 [0.74, 0.75] (probe R² 0.77) | 0.14 [0.13, 0.15] (R² 0.77) | **Not supported** in either, but see "Caveats": the readout is not a stable quantity |
| **H3D** hedged share ≤ 0.5 | **0.10** | **0.18** | **Supported** in both |
| H3D, Ellsberg set (secondary, no decision) | 0.78 | 1.03 | On urn problems the direction responds to hedging as much as to "unknown" |
| H3C, human target | — | — | Open, waiting for the supervisor |

## Behavior: the local run reproduces the hosted run

| | Qwen | Gemma |
|---|---|---|
| Agreement with the hosted run (11,766 questions): Pearson r of P / same choice | 0.993 / 97.0% | 0.998 / 99.2% |
| **Ambiguity gap, ambiguous − uniform** (1,961 problems) | **−18.5 pt** [−19.0, −17.9] | **−18.2 pt** [−19.4, −17.0] |
| Logit gap, ambiguous − uniform | −0.90 | −4.57 |
| **Hedged − uniform** ("about 50%" vs. "50%") | −1.9 pt [−2.1, −1.8] | +1.0 pt [0.5, 1.6] |
| CPC18, ambiguous − uniform (40 games) | −21.6 pt [−26.1, −17.3] | −19.5 pt [−27.1, −13.0] |
| Label-B bias (logits) | −0.2 to −0.3 | +3.5 to +5.1 |
| Higher-EV choice on `true` / `uniform` | 66% / 79% | 78% / 92% |

- **The FP8 concern is resolved.** The bf16 weights give the same answers as the hosted service.
- **The aversion is specific to missing probabilities.** Saying "about 50%" barely moves either model (−1.9 and +1.0 pt against −18 pt for "unknown").
- **CPC18 replicates the gap** at about −20 pt, roughly three times the CPC18 humans' −7 pt. Whether that comparison counts is the open human-target question.

### Synthetic Ellsberg set: P(choosing the known option)

| | Qwen unknown | Qwen hedged | Gemma unknown | Gemma hedged | Known (control) |
|---|---|---|---|---|---|
| Two-urn, gain | 0.90 | 0.81 | 0.92 | 1.00 | 0.50 |
| Two-urn, loss | 0.80 | 0.73 | 0.55 | 0.92 | 0.50 |
| Single-urn, gain | 0.71 | 0.63 | 0.60 | 0.74 | 0.48–0.51 |
| Single-urn, loss | 0.65 | 0.67 | 0.51 | 0.70 | 0.50–0.74 |

- **Both models show the Ellsberg pattern** in the gain frame.
- **Gemma's aversion to unknown odds disappears in the loss frame** (0.55 and 0.51), the reflection effect most human studies report. **Qwen's doesn't** (0.80 and 0.65), like the single-urn result of Voorhoeve et al. (2016).
- **On urns, unlike choices13k, "about 50 red balls" is also avoided.** Gemma avoids it even more than an unknown ratio. This is exploratory, and the items aren't validated on humans.

## Activations (held-out folds, analysis set only)

| Residual state | 6 | 12 | 18 | 24 | 30 | 36 | 42 | 48 | 54 | 60 |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen: H3B readout, ambiguous | 0.61 | 0.70 | 0.76 | 0.67 | 0.41 | 0.36 | 0.25 | 0.39 | 0.55 | 0.49 |
| Qwen: H3B readout, uniform | 0.47 | 0.47 | 0.47 | 0.47 | 0.47 | 0.47 | 0.47 | 0.48 | 0.47 | 0.47 |
| Qwen: hedged share (H3D) | 0.30 | 0.31 | 0.42 | 0.47 | 0.34 | 0.10 | 0.11 | 0.14 | 0.10 | 0.10 |
| Qwen: ρ(projection gap, behavioral logit gap) | 0.23 | 0.10 | 0.17 | 0.25 | −0.14 | −0.41 | −0.54 | −0.54 | −0.50 | −0.51 |
| Gemma: H3B readout, ambiguous | 1.05 | 0.49 | 0.57 | 0.57 | 0.17 | 0.23 | 0.06 | 0.10 | 0.18 | 0.17 |
| Gemma: hedged share (H3D) | 0.16 | 0.38 | −0.04 | 0.14 | 0.31 | 0.30 | 0.15 | 0.16 | 0.15 | 0.17 |
| Gemma: ρ(projection gap, behavioral logit gap) | 0.06 | 0.06 | −0.07 | −0.03 | −0.11 | −0.34 | −0.57 | −0.53 | −0.49 | −0.51 |

- **The probes are valid where they're supposed to be.** The logistic probe separates ambiguous from uniform (AUC 1.0), and its shuffled-label control sits at 0.52–0.54. The stated-probability probe has R² ≈ 0.75 at every layer, and reads the uniform twins as 0.47 at every layer.
- **From the middle of the network on, the direction tracks behavior.** Problems with a larger projection gap get more avoidance (ρ ≈ −0.5 from about state 36 in both models). Exploratory.

## Causal tests (confirm split, 686 held-out problems)

**Qwen, layer 35:**
- **Mean-ablation** closes 15 / 31 / 46 / **61%** of the gap at weights 0.25 / 0.5 / 0.75 / 1. It moves the uniform twins by only 0.4 pt.
- **Ablating every layer** closes 108% [102, 114].
- **Steering** gives a clean two-sided dose response:
  - −2 / −1 / −0.5 × the gap: closes 87 / 55 / 31%
  - +0.5 / +1 / +2: widens the gap by 30 / 58 / 87%
  - At +2, answer mass drops to 0.81 and the higher-EV share to 57%, so that strength is not surgical.
- **Out of distribution (Ellsberg),** the layer-35 ablation barely moves the urn choices (0.77 → 0.73). Ablating all layers brings them to 0.58.

**Gemma:**
- **No layer gives a consistent effect.** On the selection split, the closures by layer jump between −0.19 and +0.23.
- **The confirm test at layer 39** closes 15%.
- **Ablating all layers *widens* the gap** (−113%).
- **Steering moves in the expected direction but weakly** (−2 × gap closes 21%).

## Caveats that change how this reads

1. **H3A (a) is uninformative.** "Unknown" vs. "50%" is different text, so any layer separates the two (AUC 1.0) even with the length direction removed. The diff-of-means shuffled control (0.45–0.73) is also too weak to help: swapping labels in a random half of the problems leaves a small residue of a very large difference. The logistic-probe control (about 0.53) behaves as intended. H3A rests on the causal part (b).
2. **H3B's readout is not a measurement of an assumed probability.**
   - The uniform readout is 0.47 at every layer, but the ambiguous readout swings with the layer: from 0.25 to 0.76 in Qwen, from 0.06 to 1.05 in Gemma.
   - The probe was trained on prompts with numbers and is extrapolating to prompts without them.
   - The pre-registered layer rule (best R²) chooses among layers whose R² differ by 0.03, so the verdict depends on a near-arbitrary choice.
   - The frozen verdict is "not supported". The honest reading is that **this probe cannot answer H3B**, not that the model holds a belief of 0.74 (Qwen) or 0.14 (Gemma). Report it that way.
3. **Gemma on the probability scale: ruled out (exploratory rerun, job 4255).**
   - Gemma's answers are saturated (its logit gap is −4.6 against Qwen's −0.9), so a sizeable logit shift could hardly move P.
   - We therefore reran job 2 after the freeze, with closure measured on the log-odds scale (`results/local/gemma/causal_logit.json`). Same split, layer 39 again chosen by the frozen probability rule.
   - On log-odds, mean-ablation at w = 0.25 / 0.5 / 0.75 / 1 closes 3 / 6 / 10 / **14% [11, 18]**, against 15% on P.
   - Zero-ablation closes 18%. Steering at −2 / +2 gives +23% / −7%. Ablating every layer gives −87% (against −113% on P).
   - On the selection set, the best logit-scale layer is still 39 (18%); no other layer exceeds 9%.
   - **Saturation does not explain the failure.** Gemma does not route its ambiguity aversion through a single diff-of-means direction at one layer.
4. **The "about" control behaves differently in the two stimulus sets.** On choices13k the hedged twin is behaviorally like a stated probability, and the direction ignores it (H3D passes). On urns, hedging is avoided like ambiguity, and the direction responds to it. The direction seems to follow what the model *treats* as ambiguous, not the word "unknown" itself. That's an attractive reading, but it's post hoc and needs its own test.

## What this means for the hypotheses (Qwen)

- **A causally used, specific ambiguity direction exists in Qwen.** Removing it at layer 35 closes most of the gap without changing risky choices, steering moves aversion in both directions, and hedged wording doesn't trigger it on choices13k.
- **Gemma doesn't replicate,** on the pre-registered probability scale or on the exploratory log-odds scale. The claim can't be called general across models.
- **H3B is untested in practice,** because the probe can't read a belief out of prompts without numbers.
- **Behaviorally,** "uniform prior plus extra avoidance" still describes both models: their ambiguous choices rank like the uniform twin (ρ 0.77 / 0.88), and they sit 18 pt below it.
