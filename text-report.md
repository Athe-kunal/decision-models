# Text decision models: robustness report

Checks on the four released UltraBERT-380M checkpoints (`Athekunal/ultrabert-jev-380m-*`).
Each one is a single training run, not the multi-run average in the paper.
Held-out split `reason_long_nimble`: dev has 1,300 rows, test has 5,015.
Accuracy is the macro mean over the 13 datasets.

- Script: `robust_eval.py`, kept in the session scratchpad.
- Run folders: `runs/eval380_<recipe>`.
- Raw results: `runs/robust_eval/<recipe>.json`.

## Finding 1: fp16 weights are as accurate as fp32 (2026-12-23)

The 4 settings were scored on the release option order. Each cell is dev / test accuracy (%), followed by the number of test rows whose answer differs from the paper setting.

| Recipe | fp32 weights + bf16 autocast (paper) | bf16 weights | fp16 weights + fp16 autocast | fp32, no autocast |
|---|---|---|---|---|
| softmax yes | 71.1 / 68.7 | 71.0 / 68.8 (143) | 71.2 / 68.8 (83) | 71.3 / 68.7 (86) |
| softmax yes−no | 72.9 / 72.6 | 72.9 / 72.6 (27) | 72.9 / 72.6 (20) | 72.9 / 72.6 (20) |
| sqrt-softplus | 73.2 / 71.9 | 73.2 / 71.8 (25) | 73.2 / 71.8 (16) | 73.2 / 71.8 (16) |
| sigmoid-norm | 72.9 / 71.9 | 72.5 / 71.8 (41) | 72.8 / 71.9 (24) | 72.8 / 72.0 (21) |

- **fp16 is safe.**
  - There are no NaN rows.
  - fp16 differs from the paper setting on about as many rows as full fp32 does. The paper setting itself is the noisy one.
- **The paper's claim that "bf16 weights change MuSiQue by up to 8 points" does not reproduce.** On these checkpoints, bf16 moves MuSiQue by at most 2 points on dev and 0.3 on test, and the macro accuracy by at most 0.4.
- **The paper should be updated:**
  - Serve in fp16 (or bf16). The expected peak memory is about 1.9 GiB against Qwen3-0.6B's 2.2 GiB, so the encoder is likely lighter, not heavier. This needs re-measuring with the memory script.
  - Rewrite or drop the precision section.

## Finding 2: order sensitivity comes from near-ties (2026-12-23)

Paper precision. Option order 0 is the release order and orders 1–7 are random, seeded per row.

| Recipe | changed over 4 random orders (test) | change rate by top-2 margin quartile, low → high (test) | single random order | average p over 4 orders | average over 8 orders | any order correct (oracle) |
|---|---|---|---|---|---|---|
| softmax yes | 14.0% | .40 / .12 / .04 / .00 | 68.3 | 69.3 | 69.3 | 76.1 |
| softmax yes−no | 14.4% | .40 / .11 / .02 / .01 | 72.1 | 73.0 | 73.1 | 79.6 |
| sqrt-softplus | 12.4% | .34 / .11 / .02 / .00 | 71.8 | 72.7 | 72.4 | 78.2 |
| sigmoid-norm | 13.3% | .38 / .11 / .03 / .00 | 72.1 | 72.5 | 72.5 | 78.3 |

The release-order baselines (test) are 68.7, 72.6, 71.9 and 71.9.

- **The answer changes are almost all on near-ties.**
  - In the lowest-margin quarter of rows, 34–40% of answers change.
  - In the top quarter, the rate is about 0.
  - The 14% is the model being unsure, not a shuffling bug. More training orders won't move it, which matches what Abhinav saw.
- **Averaging over 4 orders gains +0.4 to +0.9 test points over the release order**, and +0.9 to +1.0 over a single random order.
  - On dev it is mixed (−0.5 to +0.7), so dev can't choose N. We should not claim it as a tuned method.
  - Report it as robustness: averaging removes the dependence on order at 4× the cost.
- **There is headroom:** the oracle over 8 orders is 6–8 points above the release order. The near-tie rows are where a consistency loss or more data would pay off.

## Finding 3: one seed changes the recipe ranking (2026-12-23)

The released yes−no checkpoint is the seed-1 run. On test it scores 72.6, above the sigmoid-norm checkpoint's 71.9, and on MuSiQue it scores 74.2 against 68.8.

The paper's sigmoid-norm story is "+0.8 over yes−no, mostly from MuSiQue", averaged over runs. That gap is smaller than the spread between seeds within one recipe.

Before Jan 4, the paper should:

- report the spread between runs for each recipe, not just the mean;
- stop presenting sigmoid-norm as the better recipe.

## What makes the paper unscientific, and how to fix it (2026-12-23)

Each item says what was done, why it's a problem, and the fix. We'll fix them one at a time, in this order: 1 → 2 → 3, then 7, 4, 10, 11, and the rest.

### A. Problems that threaten the headline claims

1. **The recipe ranking is smaller than seed noise.**
   - Sigmoid-norm "+0.8" has an interval of [0.2, 1.3], but that interval only resamples test rows, not training runs.
   - One extra yes−no seed beats sigmoid-norm by 0.7 overall and by 5.4 on MuSiQue (Finding 3).
   - Fix: decide the number of seeds before training, report the mean ± spread across runs, and test the difference at the run level (bootstrap over seeds × rows).
2. **The tuning budget is unequal between encoder and decoder.**
   - The encoder got 2 sweeps of 4 learning rates (yes and sigmoid-norm); yes−no and sqrt-softplus reused that choice. Qwen got 3 learning rates.
   - Weight decay, schedule and token limit differ (0.1 vs 0.01, 5% warmup vs 100 steps).
   - Encoder settings were copied from the UltraBERT model card, with no equivalent search for Qwen.
   - Fix: give every model the same grid and the same number of runs, chosen by the same dev rule, and state the budget.
3. **Model selection used single runs on a noisy dev set.**
   - Dev has 100 rows per dataset, so the macro accuracy has an SE of about 1.2 points.
   - Learning rates were picked by gaps of 0.1–0.5 from one run each ("for Qwen the two best rates differ by 0.1").
   - Fix: select by the mean over seeds, or report that the choice is within noise and pick by a rule fixed in advance.
4. **The mechanism story was written after the result (sigmoid-norm "as DeepSeek gating").**
   - The motivation (decoupling the options, no dependence on K) doesn't match the formula: it still normalises over K.
   - Our own data argue against it: the gold sigmoid averages 0.049, so it behaves almost like a softmax.
   - Sqrt-softplus was added afterwards to explain the result and failed to; the paper ends with "we cannot say which property".
   - Fix: state each hypothesis with a test that could falsify it, for example "the gain comes from the (1−σ) gradient damping on confident rows", tested against label smoothing or a capped score.

### B. Weak supporting evidence

5. **Subgroup claims picked after seeing the results.** "The gain is concentrated in MuSiQue" was found by scanning 13 datasets of about 400 rows each. That is a multiple-comparisons problem: either correct for it, or call it exploratory.
6. **The ablation table uses one run per variant on dev.** This covers yes vs yes−no, the "correct/incorrect" wording test, and Nimble's swing from 55 to 43. The paper admits these runs are noisy, yet draws conclusions from them.
7. **The precision claim doesn't reproduce.**
   - "bf16 weights changed MuSiQue by up to 8 points" is followed by "presumably… we did not trace where". Re-scoring found at most 2 points (Finding 1).
   - The switch to fp32 came from one diverging training run that was never logged.
   - Fix: report the re-measurement or delete the claim. Use fp16 for serving.
8. **The sensitivity table is measured on dev**, the same rows used for selection, with one draw of 4 orders. "The score does most of the work" is a causal claim drawn from 4 single checkpoints. "Largest gradient norm", one batch's value, is used as evidence.
9. **Evidence head:**
   - The generated labels were never checked against human labels.
   - The head is one run, and the threshold is tuned on very few dev rows.
   - There is no faithfulness (LDS) score for the head, while the baselines get one.
   - The comparison is uneven: the head is trained on labels, while AT2 and ContextCite are not.

### C. Setup and reporting

10. **Dev and test can share documents (the split is by row).** Rows from one document are correlated, but the bootstrap treats them as independent. Fix: split by document, or run a cluster bootstrap.
11. **The reproductions are never checked against the original.** Our Qwen LoRA numbers are never compared with LLM-as-Jev's published ones, so we can't show the baseline is faithful.
12. **The training data size has no rationale.** 1,000 rows per dataset and one epoch is an arbitrary operating point, with no curve showing the conclusions hold at other sizes.
13. **The latency comparison mixes implementations.**
    - The encoder runs packed attention; the decoder runs a custom trie scorer.
    - Latency was timed on the LoRA checkpoints, while accuracy comes from the full fine-tune.
    - Weight precision differs: fp32 for the encoder, bf16 for Qwen.
14. **Contamination is checked only on our side.** We filter training data against the external benchmarks with 13-grams, but say nothing about the benchmarks being in UltraBERT's or Qwen's pretraining data.

**Open decision:** fixing item 1 means reporting the spread across runs, which can't be read without the number of runs. The paper's current rule is not to mention seed counts.

**Before any new training:** write the protocol here first: the hypotheses, the seeds, the grid, the selection rule and the test, each fixed in advance.
