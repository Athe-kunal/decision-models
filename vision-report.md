# Vision report

Running log of the SigLIP 2 + UltraBERT / Qwen3 vision experiments: what was run,
what it showed, and what changed because of it. Newest findings first within each
section. Recipe and architecture live in `docs/vision.md`.

## Current status (2026-12-21)

- **Best model:** UltraBERT-380M, decisions only (`vision.box_weight=0`). It scores 0.585 on the test part, and **0.567 with every image replaced by gray**.
- **The image adds about 2 points.** The model mostly answers from the question and options, not the image.
- **Boxes are deferred.** At every weight tried, the box loss hurt decisions, and the boxes never beat a box around the whole image.
- **Split without GeoEvidence built** (`splits/vision_grounded_nogeo`, 10 min): train is Visual7W 9,978 + VSR 2,022 = 12,000 rows (VSR was 706); eval is Visual7W 500 + VSR 202.
- **Filtering didn't help (2026-12-22).** 380M trained decisions-only on the filtered split scores 0.536 on the test part with real images and 0.529 with gray: the image is worth 0.7 points, against 1.8 unfiltered. VSR, which has 2,022 balanced rows that only the image can answer, is still at chance (0.471). The image information isn't reaching the decision, so the data mix isn't the bottleneck.
- **Filtered split built** (`splits/vision_grounded_filtered`): 29% of the 34,894 pool rows were answerable from text and dropped. The 12k train split is Visual7W 8,753, GeoEvidence 2,020, VSR 1,227; eval is unfiltered. VSR kept rows lean "No" (see below).

## How we pick training rows: gray-image filtering

**Rule:**
1. Score every training row with the **base model**, giving it a uniform gray image in place of the real one.
2. If the base model already picks the correct answer, the row teaches nothing about images. It gets dropped from training.
3. We train only on rows the model can't get right without looking.

- **Base model:** the model before vision training, which is pretrained UltraBERT plus the untrained projection. It is the step-0 model the trainer scores as `eval base`.
- **Gray image:** a plain mid-gray square (pixels = 0 after normalisation), not a grayscale version of the photo. Question and options are unchanged.

**Guarding against lucky guesses.** With 4 options, a random pick is right 25% of the time; on yes/no, 50%. A single gray-image pass would drop that share of genuinely visual rows by luck. So a row counts as text-answerable only if the base model gets it right in every pass, with the options reordered each time. Over K passes, a pure guess survives with probability 0.25^K (4 options) or 0.5^K (yes/no).

**Why:** rows the text answers reward the shortcut. Training takes the cheapest route to a lower loss, and that route is reading the text, so the image pathway never has to learn.

### Implementation

- **Filter model:** `Athekunal/ultrabert-jev-380m-softmax-yes`, the text-trained 380M decision model (the featured lr 1.5e-5 run). It is laid out as `runs/text_ultrabert_380m` and has no vision tower, so "gray image" means the image is removed.
- **Pipeline:** `configs/data/vision_grounded.yaml` (GeoEvidence back in) is built with `train_rows=1000000` into `splits/vision_grounded_pool`. Then `decision-models-filter-vision` (`data/vision/text_filter.py`, 3 passes) writes `keep_ids.txt`, and the build is rerun with `keep_ids=` into `splits/vision_grounded_filtered`. Only train rows are filtered; eval stays as is.
- **Smoke test** (300 train rows, 32 s): answered in 1 order 0.42 / 0.40 / 0.53, in all 3 orders 0.33 / 0.30 / 0.32 (Geo / Visual7W / VSR).
- **VSR caveat:** on yes/no, a model that always says "No" is right in every order, so the filter also drops rows that match the model's yes/no bias. VSR's 0.32 is above the 0.125 a pure guess would get.
- **Limitation:** this model never saw these datasets. The vision model learns dataset-specific tells during training (0.57 with gray images), which this filter can't see. A stronger filter would be a model trained on these rows with gray images.

### Result (2026-12-22)

Pool build 35 min, filter 48 min (GPU 0), final build 35 min.

| Source | Pool train rows | Answerable from text (dropped) | Kept | In the 12k split |
|---|---|---|---|---|
| GeoEvidence | 5,451 | 1,664 (31%) | 3,787 | 2,020 |
| Visual7W | 27,421 | 7,565 (28%) | 19,856 | 8,753 |
| VSR | 2,022 | 795 (39%) | 1,227 | 1,227 |
| **Total** | 34,894 | 10,024 (29%) | 24,870 | 12,000 |

**Problem: VSR's yes/no bias.** The filter dropped 62% of "Yes" rows but only 14% of "No" rows. The text model leans to "Yes", and reordering two options can't hide that. So the kept VSR rows are 68% "No" (835 against 400), which would teach the vision model to answer "No". The VSR pool was 52% "Yes" before filtering.

**Visual7W question types barely differ:**

| Question word | Dropped |
|---|---|
| what | 26% |
| where | 25% |
| why | 33% |
| who | 36% |

The text model doesn't know Visual7W's priors. The vision model, once trained, answers "why" at 0.95 with gray images. This is the limitation noted above.

### Training on the filtered split (2026-12-22)

- **Final split:** Visual7W 8,107, GeoEvidence 1,871, VSR 2,022 (No 971 / Yes 1,051); eval unchanged (VSR 101 / 101). Rebuild 6 min (images cached), training 36 min.
- **Training loss:** 0.97 → 0.63 by step 375. The model still learns the text side.

| Test part (902 rows) | Geo | Visual7W | VSR | All |
|---|---|---|---|---|
| Real image | 0.490 | 0.647 | 0.471 | 0.536 |
| Gray image | 0.482 | 0.635 | 0.471 | 0.529 |
| Unfiltered run, real image | 0.615 | 0.670 | 0.471 | 0.585 |

**Reading:**
- Removing the rows a text model answers made the model worse overall, mostly on Geo, and no more reliant on the image.
- 2,022 balanced VSR rows, which only the image can answer, still leave VSR at chance.
- So the image content doesn't reach the decision through the current projection, whatever the data. The next test is the pathway itself: train on VSR alone, or on COCO "is there a ___" questions. If that stays at chance, add an alignment stage (projection trained on captions).

## Finding 5: the projection never learns (2026-12-22)

Measured on `runs/ultrabert_380m_siglip2_decision` (script `pathway.py` in the session scratchpad; 24 dev rows).

**Measurements:**
- **The projection is still essentially random after training.** Linear weight std is 0.02082, against 0.02083 for PyTorch's init. The LayerNorm scale only drifted to 0.017–0.023 from its 0.02 init. Same in all three trained runs. At `head_lr` 1e-4 over 375 steps, Adam can barely move it.
- **Scale is not the problem:** image tokens have norm 0.65, text embeddings 0.69.
- **The option masks mostly ignore the image.** The 144 image tokens are about 72% of the sequence, but they get only 1–15% of the masks' attention: 2–4% through layers 1–14, rising to 8–15% in layers 15–23.
- **The image does change the mask states:** real vs gray differ by 10–30% in hidden-state norm. But the scores don't change, so the shift is not about the scene's content.
- **Layout:** 16 of 24 layers are local (±128 tokens). The masks sit about 53 tokens after the image, so local layers see only the last ~75 image tokens (bottom half of the grid). Global layers (every third) see all of it.

**Root cause:**
1. The language model is asked to read a random projection of SigLIP from only 12k rows.
2. It learns the text faster and leaves the image path alone.
3. No data filter can fix this. The projection needs its own training signal and a much higher learning rate, with the text side unable to take the shortcut.

**Proposed fix: two-stage training, as in LLaVA.**
1. **Stage 1, align the projection.** The text side is initialised from the text-trained decision model (`runs/text_ultrabert_380m_softmax_yes`) and frozen; the tower is frozen too. Only the projection trains, at lr 1e-3. The frozen text side already makes decisions and can't learn new text tells, so the loss can only drop through the image.
2. **Stage 2, train everything.** Unfreeze the text side (lr 1.5e-5) with the projection at 1e-4.

**Success check:** with the gray image, stage 1 starts at the text model's own score; real-image accuracy has to rise above it, VSR included.

### Stage 1 result: failed (2026-12-22)

Run `runs/ultrabert_380m_siglip2_stage1` (GPU 3, 34 min): text side from `runs/text_ultrabert_380m_softmax_yes`, frozen (`model.freeze_lm=true`, `format.no_token=null`), tower frozen, projection at lr 1e-3, decisions only, filtered split. 5.0M trainable parameters.

| | All | Geo | Visual7W | VSR |
|---|---|---|---|---|
| Test, real image | 0.331 | 0.282 | 0.250 | 0.461 |
| Test, gray image | 0.356 | 0.287 | 0.260 | 0.520 |

- **Chance level, and gray beats real.** Train loss went from 1.45 (first 75 logged steps) to 1.21 (rest): just the warmup settling, not learning. The projection did move (W std 0.0208 → 0.0229), so the learning rate was not the limit.
- **Why:** the 12k filtered rows are, by construction, the rows the frozen text model gets wrong, and each carries one hard visual question. That is far too little signal to teach a random 768→1024 map how to talk to a frozen BERT. LLaVA aligns its projection on ~558k image-caption pairs before any task data.
- **Next:** stage 1 needs an alignment task with plenty of rows that only the image can answer. Image-caption matching as a decision fits our format with no new machinery: "Which caption describes the image?", the true caption against 3 captions of other images (e.g. COCO captions, 118k images × 5 captions). The text alone can't pick the answer, and SigLIP was trained for exactly this match, so the gradient reaches the projection.

### Evidence so far (per source, before row filtering)

Gray-image accuracy of the 380M decisions-only model on the test part:

| Source | Gray image | Real image | Uplift | Decision |
|---|---|---|---|---|
| GeoEvidence | 0.588 | 0.615 | +2.7 | dropped whole (also: evidence ~37 px at 384 px) |
| Visual7W | 0.642 | 0.670 | +2.8 | kept, to be row-filtered |
| VSR | 0.471 | 0.471 | 0.0 | kept: the gray image is at chance, so only the image can answer it |

## Setup

| Part | Choice |
|---|---|
| Tower | SigLIP 2 Base, 384 px, 16 px patches, frozen |
| Image tokens | 576 patches, 2×2 average-pooled to 144 (`vision.pool: 2`) |
| Projection | 768 → 1024 linear + LayerNorm, learning rate `vision.head_lr` 1e-4 |
| Text model | UltraBERT-150M / 380M (full fine-tune, lr 1.5e-5, listwise loss), or Qwen3-0.6B (LoRA) |
| Data | `configs/data/vision_grounded.yaml`, 12,000 train rows; every row has an answer and an evidence box |
| Eval | dev = fixed 100 rows per dataset (300 total); test = every other eval row (902) |

## Runs

All runs on one A100 (GPU 0 or 1). Dev = 300 rows, so ±5 points per dataset is noise.

| Run | Time | Dev before → after | Test (902) | Test, gray image | Notes |
|---|---|---|---|---|---|
| 150M, Visual7W + ScienceQA, 576 tokens, sigmoid_norm | 42 min | 0.330 → 0.295 | | | no learning: option scores saturated together |
| 150M, grounded, before fixes | | 0.300 → 0.347 | | | no learning; run unreliable (two trainings wrote to one folder) |
| 150M, grounded, fixes (pool 2, box weight 0.1, frozen tower, listwise) | 40 min | 0.353 → 0.563 | 0.463 | 0.450 | dev result was luck |
| 150M, as above, box head lr 1e-3, 2 epochs | 79 min | 0.353 → 0.340 | | | decision stuck at ln 4; boxes = whole-image box |
| Qwen3-0.6B, pool 2, box weight 0.1 | 105 min | 0.327 → 0.380 | | | gradient norm 100s–3,500 |
| 380M, grounded, fixes | 37 min | 0.400 → 0.497 | | | loss only starts falling after step 100 |
| **380M, decisions only** | 36 min | 0.400 → 0.600 | **0.585** | **0.567** | best; image worth ~2 points |
| 380M, decisions only, filtered split (VSR exempt) | 36 min | 0.400 → 0.540 | 0.536 | 0.529 | image worth 0.7 points; Geo 0.49 (was 0.615) |
| 380M stage 1: text model frozen, projection only (lr 1e-3), filtered split | 34 min | 0.367 → 0.367 | 0.331 | 0.356 | chance; projection can't align from 12k hard rows |

Per dataset, 380M decisions only, test part:

| | Geo | Visual7W | VSR |
|---|---|---|---|
| Real image | 0.615 | 0.670 | 0.471 |
| Gray image | 0.588 | 0.642 | 0.471 |
| Chance | 0.25 | 0.25 | 0.50 |

## Finding 1: the model barely uses the image

**Test:** keep each question and its options, replace the image with mid-gray (pixels = 0), and score the test part.
- **Script:** `blind_eval.py` in the session scratchpad. It patches `Vision.pixels`, then calls `evaluate.main`.
- **Result:** 150M scores 0.463 with real images and 0.450 with gray; 380M scores 0.585 and 0.567.
- **Boxes:** box IoU doesn't change either.
- **VSR**, the one dataset text can't answer, sits at chance with or without the image.

**How a gray-image model still gets 0.57:**
1. **Chance:** about 31% on this mix (25% on 4 options, 50% on yes/no).
2. **Common sense from the question:** pitches are rectangles, birds fly.
3. **Tells in the options:** wrong options often read differently from the gold one. In GeoEvidence routes, the wrong options are absurd ("drive through private residential yards", "drive over crop rows").

Training takes the cheapest route to a lower loss: reading the text. The image pathway (a projection trained from scratch) never has to learn.

## Finding 2: dev (300 rows) is too noisy to choose settings

- The same 150M model scores 0.563 on dev and 0.463 on test.
- Pool 2, the box-head learning rate and 150M vs 380M were all chosen on dev, so they are within noise.
- **From now on:** report the test part plus the gray-image score for every vision run.

## Finding 3: the 64-row overfit test proved nothing about images

The text-only run also memorised all 64 rows (1.0). So "it learns 64 rows" never showed the image was used.

| 64-row overfit (150M) | Train accuracy |
|---|---|
| Text only | 1.0 |
| 576 tokens, box loss on / off | 0.38 / 0.37 |
| pool 2, box weight 1 / off / 0.1 | 0.49 / 0.99 / 1.0 |

What it did show: 576 tokens against a ~60-token question kept optimisation from working at all. That is why we pool to 144.

## Finding 4: data audit

**Clean:**
- No image is shared between train and eval.
- Boxes are valid normalized xyxy.
- The full-frame resize keeps box coordinates.
- Gold answers are spread evenly over option positions.

**Training mix:**

| Source | Train rows | Share | Gray-image accuracy (test) |
|---|---|---|---|
| Visual7W | 9,176 | 76% | 0.64 |
| GeoEvidence | 2,118 | 18% | 0.59 |
| VSR (yes/no) | 706 | 6% | 0.47 (chance) |

94% of the training rows can be answered largely from text.

### GeoEvidence: dropped

| Question type | Rows | Gray image | Real image |
|---|---|---|---|
| category | 71 | 0.76 | 0.86 |
| shape | 75 | 0.68 | 0.68 |
| counting | 66 | 0.62 | 0.62 |
| full (route planning) | 50 | 0.56 | 0.56 |
| color | 67 | 0.48 | 0.52 |
| position | 71 | 0.41 | 0.42 |

- **Text answers it:** gray-image scores are far above the 25% chance level.
- **The evidence is too small:** source tiles are 10,000 px, resized to 384 px. The median evidence box is 37 px across, and a quarter are under 19 px. Questions like "count the skylights on that roof" can't be answered at 384 px.

### Visual7W: candidates to drop by question type

| Question word | Rows | Gray image | Real image |
|---|---|---|---|
| why | 20 | 0.95 | 0.90 |
| when | 5 | 0.80 | 0.80 |
| where | 90 | 0.72 | 0.69 |
| what | 213 | 0.60 | 0.67 |
| who | 65 | 0.57 | 0.58 |
| how | 7 | 0.57 | 0.57 |

- Only "what" gains from the image.
- "Why", "when" and "where" are answered from text.
- 212 of the 500 Visual7W eval questions appear word for word in train, on different images.

**Filtering rule (agreed):** drop rows the base model answers correctly with a gray image; see "How we pick training rows" above.

## Changes made

**Data:** `configs/data/vision_grounded.yaml`
- GeoEvidence removed.
- VSR weight raised to 35, so the sampler takes every binary VSR row; Visual7W fills the rest of the 12k.
- VCR still off.
- Built to `splits/vision_grounded_nogeo` (command-line `out=` override), so the old split, which earlier runs were scored on, stays intact.

**Code** (uncommitted):
- `vision.pool`: average-pool the patch grid.
- `vision.freeze_tower`.
- `vision.head_lr`: a separate learning rate for the projection and box head.
- The box loss reads the answer state without moving it (`.detach()`).
- Box IoU / hit@0.5 in evaluation.
- Listwise loss in the UltraBERT vision configs.

**Blog:** the vision stepper now shows 144 tokens. It still shows box weight λ = 0.1; update it once the recipe settles.

## Boxes (deferred)

| Dev box IoU / hit@0.5 | Geo | Visual7W | VSR |
|---|---|---|---|
| Box around the whole image | 0.151 / 0.14 | 0.153 / 0.09 | 0.310 / 0.23 |
| 150M, box weight 0.1 | 0.043 / 0.00 | 0.138 / 0.08 | 0.256 / 0.13 |
| 150M, box head lr 1e-3, 2 epochs | 0.136 / 0.14 | 0.161 / 0.13 | 0.311 / 0.25 |
| 380M, box weight 0.1 | 0.113 / 0.11 | 0.132 / 0.10 | 0.317 / 0.26 |

No run beats the whole-image box. The box loss also slowed or stopped decision learning: box head at lr 1e-3 kept the decision loss at ln 4; 380M with boxes had dev 0.497, against 0.600 without.

## Next steps

1. ~~Fix the VSR yes/no bias~~ Done: VSR is exempt (`text_filter exempt=[vsr]`). All 2,022 rows are kept, 52% "Yes". Its gray-image accuracy is already at chance, so filtering it only added bias. The manifest now records the yes/no balance (`train_binary_answers`, `eval_binary_answers`).
   - Only VSR is yes/no. Visual7W and GeoEvidence are 4-option; gold positions are 25% each, and no answer exceeds 7%.
   - The keep list (`keep_ids_vsr_exempt.txt`) is the 3-pass list plus every VSR id. That matches rerunning the filter with `exempt=[vsr]`, since rows are scored independently.
2. ~~Train 380M decisions-only on the filtered split~~ Done: 0.536 real / 0.529 gray; the image is still unused.
3. Two-stage training (Finding 5): first align the projection with the text side frozen (initialised from the text decision model, lr 1e-3), then train everything.
3. Make the gray-image evaluation a config flag (it is a scratch script today).
4. If the image still adds little, add an alignment stage: train the projection alone, with UltraBERT frozen, on image captions using masked-word prediction.
5. Baselines: text-only UltraBERT on the same rows; Qwen3 decisions only.
6. Boxes, later.
