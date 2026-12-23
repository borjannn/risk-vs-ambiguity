# Task 28: loss framing (behavioral part)

Exploratory. Analysis set only (1,961 choices13k problems: 842 gain, 1,021 mixed, 98 loss, by Option B's outcomes). Code: [`scripts/loss_framing.py`](../scripts/loss_framing.py); numbers: [`loss_framing.json`](loss_framing.json). Closure by frame comes from job 4.

Ambiguity gap in points (ambiguous - uniform twin), and the loss-minus-gain difference (positive = weaker avoidance for losses):

| Model | Gain | Mixed | Loss | Loss - gain, raw | Loss - gain, matched on baseline | Loss problems matched |
|---|---|---|---|---|---|---|
| Qwen3.8-27B | -18.2 | -19.7 | -8.7 | +9.5 [8.0, 11.1] | -1.5 [-2.7, 0.4] | 98 |
| Gemma-4-31B | -15.7 | -21.5 | -5.6 | +10.1 [5.4, 14.1] | +2.1 [-1.8, 5.6] | 98 |
| Llama-3.1-8B | -13.5 | -13.7 | -11.1 | +2.4 [0.1, 4.6] | +1.0 [-0.4, 2.4] | 91 |
| Qwen3.5-9B | -17.3 | -19.3 | -17.1 | +0.2 [-1.0, 1.4] | -1.3 [-2.3, -0.4] | 96 |
| Qwen3.5-9B-Base | -17.8 | -17.1 | -11.9 | +5.8 [3.9, 7.8] | +1.4 [0.4, 2.5] | 98 |

- **Raw:** in points, avoidance is weaker for losses in four of five models, only marginally in Llama.
- **Matched:** in Qwen3.8, Gemma and Llama there is no clear difference once problems are matched on baseline P(uniform), so the raw difference largely tracks the lower baseline of loss options (Qwen 0.27 vs. 0.55, Gemma 0.22 vs. 0.70). Qwen3.5-9B then avoids losses slightly more, its base model slightly less.
- **What this does not show:** a confidence interval that includes 0 is not evidence of no difference. Nor is this shown to be a floor effect: the raw gaps of Qwen and Gemma also differ in logits, where there is no floor. Loss framing may itself lower the baseline, and matching cannot separate the two.
- **Match quality:** in Qwen, 17 of the 98 loss problems have fewer than 5 matches.
