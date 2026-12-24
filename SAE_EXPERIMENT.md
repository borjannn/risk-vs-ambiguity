# What is the avoidance made of? Sparse autoencoder features

**Status: DRAFT, written 2026-12-24 for review. Nothing here has been run on a real model.** It becomes fixed when both of us agree and the commit is tagged `sae-v1`; until then only the pilot (40 problems) runs. It is exploratory and changes nothing in [`PREREGISTRATION.md`](PREREGISTRATION.md). What had been seen when it was written is the same as in [`AMBIGUITY_EXPERIMENTS.md`](AMBIGUITY_EXPERIMENTS.md), and so is what has been seen since (its update).

**Change on 2026-12-24, before the tag and before any SAE run:** E0-E3 also require that the model still answers. The Gemma pilot of [`MECHANISM_EXPERIMENTS.md`](MECHANISM_EXPERIMENTS.md) showed that an edit can look successful while P(A) + P(B) falls to almost nothing. The bar here is relative, at least 90% of what the unedited model gives, because Qwen3.5-9B-Base starts at only about .89 and would miss a fixed .9 without any edit. Borjan has to agree to this before the tag.

## Question

Job 2 found *a* direction that carries part of the avoidance. It does not say what the direction means. A sparse autoencoder (SAE) rewrites the model's state as about 100 active features out of 65,536, many of which can be named. **Which features turn "unknown" into avoidance, and are they about missing information, danger, or something else?**

SAEs are used here to *explain* the direction, not to replace it as a way of controlling the model.

## Models

| Key | Model | Autoencoder | Role |
|---|---|---|---|
| `qwen35base` | Qwen3.5-9B-Base | [Qwen-Scope](https://arxiv.org/abs/2605.11887), 65,536 features, 100 active | First: jobs 1 and 2 are done (gap -17.1 points, layer 19) |
| `qwen35big` | Qwen3.5-27B | Qwen-Scope, 81,920 features, 100 active, trained on this instruct model | Decides. Needs jobs 1 and 2 first |
| `qwen35` | Qwen3.5-9B | That of the base model | Optional. The SAE is borrowed, so E0 matters more |

No SAE was found for Qwen3.8-27B or Gemma 4 31B. Running jobs 1 and 2 unchanged on Qwen3.5-27B also shows whether Qwen3.8's closure of .61 is unusual for a model of its size. The layer is always the one job 2 selected; no other layer is tried.

## Problems

What the two other experiments leave over, chosen the same way: `sae_fit` 300, `sae_select` 100, `sae_test` 300. The pilot uses the 40 dev problems. None are among the 2,513 ambiguous problems or the 452 blind ones. Both orders, averaged.

## Method

**Exchange.** Run the `unknown` prompt, but give chosen features the values they have in its 50% twin, at every matching token after the first difference. Everything else in the state stays as it was, including the part the SAE cannot explain. **Restoration** is the share of the gap this removes (0 = none, 1 = the model answers as if it had read 50%).

1. **Screen (`sae_fit`):** estimate each feature's effect as its change between twins times the slope of the answer with respect to it. Keep the 50 with the largest estimated restoration.
2. **Measure (`sae_select`):** exchange each of the 50 alone. Rank them by what they really restore.
3. **Test (`sae_test`, once):** exchange the top 1, 3, **10** and 30. The rules use 10.

Compared with, on the same prompts:

- the whole state (the ceiling), all SAE features together, and the diff-of-means direction;
- five sets of 10 other features, each matched to a chosen one on how much it changes between the twins.

## Rules

| ID | Question | Supported if (on `sae_test`) |
|---|---|---|
| **E0** | Can the SAE be trusted here? | With the state replaced by its reconstruction, at least 80% of the gap remains and the 50% twins move by at most 5 points. If not, E1-E4 are not read |
| **E1** | Do a few features carry it? | 95% CI of the restoration by 10 features above 1/3 (job 2's bar) and above that of every matched set |
| **E2** | Is it more than the word "unknown"? | The same 10 features restore at least half as much as for `unknown` in at least 4 of the 5 other phrasings. A phrasing with a gap under 3 points counts as a failure |
| **E3** | Is it more than "I prefer the other option"? | Exchanged between *stated* odds (true and 50%), they carry at most half as much of the difference |
| **E4** | Do vague numbers leave them alone? | They change at most half as much for "about 50%" as for "unknown" |

**The model must still answer.** E0-E3 also need P(A) + P(B) under the edit to stay at 90% or more of its value without the edit: for the reconstruction on `unknown` and its 50% twin (E0), and for the 10 features on `unknown` (E1-E3), on each phrasing that counts (E2) and on `true` (E3).

The phrasings are those of `AMBIGUITY_EXPERIMENTS.md`: not disclosed, "?", outcomes only, "chances that are not given", "some probability".

## Naming the features (no rule)

For each of the 10, the run saves:

- which part of the prompt it is active on, in both twins;
- the words it pushes the model towards;
- its activity on [`probes/sae_sentences.jsonl`](probes/sae_sentences.jsonl): 80 ordinary sentences in 8 groups (missing information, danger, refusal, negation, gambling, numbers, hedging, neutral), written before any feature was seen.

Each of us should name the 10 separately before comparing. A name is an interpretation: it says when a feature is active, not what the model "thinks".

## Reading the outcomes

- **E1-E4 pass:** the avoidance runs through a few features that respond to missing odds. Their names say what they are.
- **E1 fails, but all features together restore a lot:** it is spread over many features, and "one ambiguity direction" is a summary, not a mechanism.
- **E2 fails:** the features are about the word. **E3 fails:** they are about choosing in general.
- **E0 fails:** the SAE loses the behavior. Nothing follows about the model.

## Limits

- One layer. In Qwen3.5-9B-Base a single layer's direction closes only 14%, so the exchange may also restore little there. The 27B decides.
- The two are not the same measure. Job 2 sets the direction to one average value; the exchange uses each twin's own values. That is why the direction is run again here.
- Tokens without a counterpart in the twin (such as "each with probability 50%" against nothing) are not exchanged. The ceiling shows how much this costs in each phrasing.
- SAE features can split or merge ideas, and another SAE could give other features.
- These are Qwen3.5 models. Nothing here is direct evidence about Qwen3.8 or Gemma.

## How to run

On the login node (downloads: 9B-Base about 20 GB, its SAE layer 2.1 GB; 27B about 56 GB, its SAE layer 3.4 GB):

```
bash scripts/slurm/setup_sae.sh qwen35base
sbatch --partition=openlab-queue --export=ALL,MODEL=qwen35base,PILOT=1 scripts/slurm/job7.sbatch
```

For the 27B, run `scripts/slurm/submit.sh qwen35big` first and commit its `results/local/qwen35big/causal.json`; `setup_sae.sh` reads the layer from it. Without `PILOT=1` the job needs the tag.

| File | What it does |
|---|---|
| [`scripts/build_sae_probes.py`](scripts/build_sae_probes.py) | Builds the prompts and `results/sae_probes_summary.json` |
| [`scripts/sae_run.py`](scripts/sae_run.py) | GPU run: screen, measure, test, and the material for naming |
| [`scripts/analyse_sae.py`](scripts/analyse_sae.py) | Applies the rules, CPU only |
| [`scripts/test_sae.py`](scripts/test_sae.py) | Tests: blinding, simulated answers, exact identities, end to end |
