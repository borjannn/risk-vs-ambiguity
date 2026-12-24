# Where does the avoidance come from, and does thinking change it?

**Status: DRAFT, written 2026-12-24 for review. Only pilots have been run, and the rules were changed after reading them (see below).** It becomes fixed when both of us agree and the commit is tagged `mechanism-v1`; until then only the pilot (40 problems) runs. It is exploratory and changes nothing in [`PREREGISTRATION.md`](PREREGISTRATION.md). What had been seen when it was written is the same as in [`AMBIGUITY_EXPERIMENTS.md`](AMBIGUITY_EXPERIMENTS.md), and so is what has been seen since (its update).

| | Question | Script |
|---|---|---|
| **P** | Where in Qwen3.8 does "unknown" turn into avoidance? | [`scripts/patch_run.py`](scripts/patch_run.py) |
| **S** | Is Gemma's mechanism somewhere the first method did not look? | [`scripts/subspace_run.py`](scripts/subspace_run.py) |
| **T** | Does the avoidance survive when the model thinks first? | [`scripts/thinking_run.py`](scripts/thinking_run.py) |

All three run on any model. P is decided on Qwen3.8, S on Gemma, and T on both.

## Changes after the pilots (2026-12-24, before the tag)

The pilots of P on Qwen3.8, S on Gemma and T on Qwen3.8 (40 problems each) have been read, verdicts included. These changes followed. Borjan has to agree to them before the tag.

| Change | Reason |
|---|---|
| **S1-S3** also need a mean P(A) + P(B) of at least .9 under the edit, in every version it is applied to, as in job 2. Edits that miss this on `sub_select` are not chosen while another one meets it | The learned subspace passed S3 with a transfer of .92 while P(A) + P(B) had fallen to .065 on `unknown`: the model had stopped answering. No rule looked at this |
| **S3's training** also matches the twin's P(A) + P(B), not only the choice between A and B | Same. The old training goal could not see the problem |
| **T0** also needs the option read to be the one the model's own text settles on: in at least 95% of the traces that state a choice, and at least half must state one. P(A) + P(B) is reported | After thinking, P(A) + P(B) after "Answer:" averaged only .15, so the reading needed a check. In the pilot 239 of 240 traces state a choice, and all 239 agree with the reading |

- With these rules the Gemma pilot's S3 fails; S1, S2, P and T keep their pilot verdicts. The new training has not been run on Gemma yet.
- P1 failed in the pilot (.30 restored at layer 35, .5 needed). **Its rule stays as it was.**
- In the pilot, S is fitted, chosen and tested on the same 40 problems, so its scores are too high. The main run keeps the three apart.

## Problems

Drawn like those of `AMBIGUITY_EXPERIMENTS.md` (stated-probability choices13k problems, B with two outcomes, A's EV between them, none of the 2,513 ambiguous problems and so none of the 452 blind ones), from the part that experiment leaves over. Problems whose true odds are 50/50 are left out.

| Split | Problems | Use |
|---|---|---|
| `patch` | 300 | P (the position map uses the first 150) |
| `sub_fit` / `sub_select` / `sub_test` | 800 / 100 / 400 | S: fit / choose / test. P also fits its direction on `sub_fit` |
| `think` | 200 | T |
| `dev` | 40 | pilot, taken from that experiment's dev split |

Versions: `unknown` ("with probability unknown"), `p50` (its 50% twin) and `true` (the real odds). Both orders, averaged. "Job 2 layer" is the committed one (35 for Qwen3.8, 39 for Gemma).

## P. Tracing the source (activation patching)

Run the `unknown` prompt, but replace the state at one place with the state from its `p50` twin. **Restoration** is the share of the gap this removes: 0 = no effect, 1 = the model answers as if it had read 50%.

1. **Position map:** the residual stream at each group of tokens (text before the first difference, probability words, rest of B's line, Option A when it comes after B, question, template, last token), for layers from 30% to 85% of the depth.
2. **Components:** the output of each attention (or linear-attention) block and each MLP at the last token, from 12 layers before the job 2 layer to 8 after, one at a time; then the four layers up to the job 2 layer together.
3. **The direction's share:** at the job 2 layer and the last token, patch only the part along the diff-of-means direction, only the rest, or only a random direction. Also in reverse, from `unknown` into `p50`.

| ID | Prediction (Qwen3.8) | Supported if |
|---|---|---|
| **P0** | Check of the method | Patching the text before the first difference restores at most .02, either side of 0. If not, nothing in P is read |
| **P1** | The signal reaches the last token between layers 31 and 35 | Last-token restoration at most .25 four layers before the job 2 layer, and at least .5 at it |
| **P2** | It travels in the direction | At the job 2 layer, the part along the direction restores at least half of what the full state does, and more than the rest does |

Which component writes it is reported without a rule. Two things follow from how the method works and are not findings: patching the probability words early restores nearly everything, because it nearly rewrites the prompt, and patching the last token late does too, because it copies the answer.

## S. Other places and shapes for the direction

Job 2 fitted one direction on the last token and applied it everywhere at one layer. In Gemma that closed 15% of the gap. Three alternatives, each chosen on `sub_select` and tested **once** on `sub_test`:

1. **Other tokens:** directions fitted at the end of B's line or at the last token, applied everywhere or only at that token, at job 2's candidate layers. Directions at the probability words are reported too but cannot be chosen, for the reason given under P.
2. **Several layers:** each layer's own direction, over 3, 5, 9 or 17 layers around the job 2 layer.
3. **Learned subspace** (distributed alignment search): find the 1 or 8 dimensions at the last token whose exchange between twins best exchanges the answers: the choice between A and B, and the probability of giving either. Fitted at four layers around the job 2 layer.

| ID | Supported if (on `sub_test`) |
|---|---|
| **S1, S2** | 95% CI of the closure lies above 1/3 (job 2's bar), the `p50` twins move by at most 5 points, the higher-EV share on `true` falls by at most 10 points, and the model still answers: mean P(A) + P(B) at least .9 in all three versions |
| **S3** | 95% CI of the transfer lies above 1/3 and above that of a random subspace of the same rank, **and** the same subspace carries at most half as much when the odds are *stated* (`true` against `p50`), **and** the model still answers: mean P(A) + P(B) at least .9 in both |

- *Transfer* is the slope of the answer's shift on the full twin difference, across problems (0 = nothing is carried, 1 = everything).
- The last condition of S3 matters most. A learned subspace can simply hold "which option I prefer". That would also carry differences between stated odds, and would not be about ambiguity.
- If all three fail, the paper can say that Gemma's avoidance is not captured by linear directions at these places, which is a stronger statement than the present one.

## T. Thinking

- **Off:** the prompt of the main runs. **On:** the same question with the model's own thinking mode, reasoning effort "low" where the template offers it, the checkpoint's sampling settings, one sample per prompt, at most 3,072 tokens.
- **Same readout:** after the thinking ends, the answer is opened with "Answer:" and read from P(A) and P(B), as in the main runs. If the limit is reached first, the thinking is closed there and the prompt is marked.

| ID | Prediction | Supported if |
|---|---|---|
| **T0** | The method works | At most 20% of prompts hit the token limit, at least half of the finished traces state a choice, and at least 95% of those agree with the option read. If not, T1-T3 are not read |
| **T1** | Thinking shrinks the avoidance | 95% CI of (gap with thinking - gap without) above 0 |
| **T2** | It disappears | 95% CI of the gap with thinking inside ±3 points |
| **T3** | Thinking improves choices with stated odds | 95% CI of the change in the higher-EV share on `true` above 0 |

**What the traces say (no rule):** the share of `unknown` traces that assume equal odds, mention the worst case, or call the unknown a reason to avoid the option. This is a direct look at H3B. It is keyword-based, so read at least 50 traces by hand before quoting it, and remember that a stated reason need not be the real cause.

## Order and cost

Run P on Qwen3.8 and S on Gemma first, then T on both. Costs are not measured yet; the time stamps in the pilots' logs will give them. Thinking is the slowest and saves after every batch, so it can be resubmitted.

```
sbatch --partition=openlab-queue --export=ALL,MODEL=qwen,PART=patch,PILOT=1 scripts/slurm/job6.sbatch
sbatch --partition=openlab-queue --export=ALL,MODEL=gemma,PART=subspace,PILOT=1 scripts/slurm/job6.sbatch
sbatch --partition=openlab-queue --export=ALL,MODEL=qwen,PART=thinking,PILOT=1 scripts/slurm/job6.sbatch
```

Without `PILOT=1` the job needs the tag. [`scripts/analyse_mechanism.py`](scripts/analyse_mechanism.py) applies the rules; [`scripts/test_mechanism.py`](scripts/test_mechanism.py) tests everything on small random models.
