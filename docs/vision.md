# Vision decisions

[UltraBERT](#train-ultrabert-with-siglip-2) and
[Qwen3](#train-qwen3-with-siglip-2) share the same mixed splits, SigLIP 2
tower, projection, box head and trainer. The [blog walkthrough](https://athe-kunal.github.io/decision-models/blog/#vision)
compares mask scoring with the answer trie.

## Set the data directory once

With Python 3.11+ and the project dependencies, export the existing
data root before building or training. Add it to your shell profile to
keep it across sessions. Start with the Hub-only mix.

```sh
export LLM_JEV_DATA=/mnt/datasets/decisions
decision-models-build-vision --config configs/data/vision_starter.yaml
```

This puts local inputs under `$LLM_JEV_DATA/vision`, dataset caches under
`$LLM_JEV_DATA/.cache` and splits under `$LLM_JEV_DATA/splits`. The text
build and SigLIP training recipe use the same root. Model downloads keep
their Hugging Face settings. Without the variable, recipe paths use
`data/` and download caches keep their defaults. Local datasets still
need staging. Explicit CLI paths take precedence.

| Recipe under configs/data | Target | Inputs |
|---|---:|---|
| [vision_starter.yaml](../configs/data/vision_starter.yaml) | 10k | AI2D, ScienceQA-IMG and TextbookQA |
| [vision_mixed.yaml](../configs/data/vision_mixed.yaml) | 10k | Half existing text decisions, half starter images |
| [vision_mixed_grounded.yaml](../configs/data/vision_mixed_grounded.yaml) | 12k | 50% text, 35% grounded Visual7W, 15% ScienceQA-IMG |
| [vision_grounded.yaml](../configs/data/vision_grounded.yaml) | 12k | Visual7W, binary VSR and GeoEvidence (VCR off for now) |
| [vision_joint.yaml](../configs/data/vision_joint.yaml) | 100k | Twelve decision sources, with optional evidence |

The grounded warm-up uses only decisions with nonempty box labels. Pure
referring expressions and open-ended QA require different objectives. The
joint recipe includes decision-only data. Treat the weights as experiment
settings. Smaller targets still scan the sources for conflicts.

## Combine text and images

All three input forms use `schema.Example`. A text-only row has
`image=None`. An image question can have empty parts, or combine named
passages and character spans with an ImageRef and its spatial targets.
Text-only Parquet files keep the original columns. Mixed files use a
nullable image struct with a relative path, boxes, evidence and context.

Build the existing text splits with `make data`, or point the mixed recipe
at another directory containing train.parquet and eval.parquet.

```sh
decision-models-build-vision --config configs/data/vision_mixed.yaml \
  sources.text.path=/datasets/my-text-splits
```

Each text folder contributes one weighted training pool. Its original source
names and train/eval assignments are preserved. Use already cleaned text
splits with unique IDs. The evaluation cap applies per original source.
The text adapter is incompatible with require_boxes.

To supply both kinds of evidence on one prepared JSONL row, add these
fields alongside the image, options, gold and boxes.

```json
{"parts":[{"name":"Passage","text":"Revenue rose."}],"spans":[{"part":0,"start":8,"end":12}]}
```

## Prepare local sources

The Hub adapters stream training splits pinned in [download.py](../src/decision_models/data/sources/download.py). For grounded and joint
builds, stage these files first. Substitute `data` if the variable is unset.

* [Visual-CoT](https://huggingface.co/datasets/deepcs233/Visual-CoT/tree/main/metadata)
  supplies visual7w_cot_train.jsonl and vsr_cot_train.jsonl. Put these under
  $LLM_JEV_DATA/vision/visual_cot/metadata and extract the corresponding images.
  Set each images directory to the root for the record's image field.
* [GeoEvidence](https://huggingface.co/datasets/ronniejiangC/GeoEvidence-6K)
  needs train/metadata.jsonl and train/plain under $LLM_JEV_DATA/vision/geo.
  Only use the plain view. The other views mark or crop to the answer.
* The joint recipe expects a **prepared** export of
  [SEM-TAB-FACTS](https://sites.google.com/view/sem-tab-facts) under
  $LLM_JEV_DATA/vision/sem_tab_facts/train.jsonl. Render the training tables externally
  without highlighting cells and export relevant cell rectangles using the
  schema below. This builder does not parse the original XML.

```sh
decision-models-build-vision --config configs/data/vision_grounded.yaml \
  sources.visual7w.images=/datasets/v7w sources.vsr.images=/datasets/vsr
decision-models-build-vision --config configs/data/vision_joint.yaml train_rows=50000
```

The build caches decoded RGB images as lossless PNG files under the output
directory, including images from the unsampled pool. Allow space for this
cache and memory for the candidate metadata, especially for FigureQA.
Keep image files with the Parquet splits when moving them.

## Add a dataset

For ordinary decisions use adapter `prepared` with one JSON object per line.
Image paths are relative to the JSONL parent unless images is configured.

```json
{"image":"table.png","question":"Did revenue rise?","options":["Yes","No"],"gold":0,"boxes":[[0.2,0.1,0.4,0.3]],"evidence":"cells"}
```

Gold is zero-based. Boxes are normalized xyxy in the full image. Omit boxes
for missing supervision. An empty list explicitly labels no evidence.
Keep prompts free of solutions, answer letters and highlighted evidence.

Implement Adapter.decisions and optionally override the static image reader.
Each adapter receives the source name and image hash. Use self.example to
produce a validated schema.Example. Register the class in ADAPTERS for the
CLI or supply it to build as shown below.

```python
from decision_models.data.vision import adapters, build


class Quiz(adapters.Adapter):
    """Reads a local two-choice quiz."""

    def decisions(self, row):
        """Yields the decision for the image in row["image"]."""
        yield self.example(row["prompt"], row["answers"], row["index"])


source = build.Source(adapter="quiz", weight=1, path="quiz/train.jsonl")
cfg = build.Build(out="data/splits/quiz", sources={"quiz": source})
build.build(cfg, {**adapters.ADAPTERS, "quiz": Quiz})
```

## Splits and provenance

Use the same seed and eval_fraction across stages. A hash of dimensions
and decoded RGB bytes assigns every occurrence of an image to one partition,
even across source names. The default reserves about 10% of images, then
takes up to 500 evaluation examples per source. Extra held-out examples
stay out of training. Use training inputs only and provide a whitespace-
separated list of benchmark image hashes via exclude_groups. Compute these
with build.image_id on RGB images. Crops, recompressions, related pages
and semantic overlaps require separate checks.

The duplicate key includes image identity, text parts, normalized question and sorted
options. Conflicts remove the entire key. When copies agree, prefer a row
with evidence. Apply source weights after filtering, redistribute exhausted
quotas and sample without replacement. manifest.json records revisions,
local metadata hashes, counts by source and evidence, drops and shortfall.

## Consume a row in a vision model

The existing trainer reads train.parquet and eval.parquet via data.source.
Option shuffles preserve the image and evidence for the correct answer.

```python
import os

from decision_models.data import storage
from decision_models.data.vision import open_image

root = os.path.join(os.getenv("LLM_JEV_DATA", "data"), "splits/vision_joint")
row = storage.load_examples(root, "train")[0]
if row.image is not None:  # paths are absolute once loaded
    pixels = open_image(row.image.path)
    boxes = row.image.boxes  # gold supervision only
```

The model only reads pixels from the input. Keep the boxes for supervision.
VCR rationale mentions are weak targets. The baseline does not draw object
proposals or encode their IDs separately.

## Train UltraBERT with SigLIP 2

Use [the encoder recipe](../configs/train/ultrabert_siglip2.yaml) with
the usual Accelerate trainer. The mixed grounded build needs existing
text splits and the Visual-CoT Visual7W files above. ScienceQA-IMG streams
from the Hub. Inspect manifest.json for actual counts after cleaning.

```sh
# Run make data first if the text splits are missing.
decision-models-build-vision --config configs/data/vision_mixed_grounded.yaml
make train-encoder CONFIG=configs/train/ultrabert_siglip2.yaml GPUS=0
```

The default trains pretrained UltraBERT-380M at 1.5e-5 with the listwise
loss, keeps the pretrained
[SigLIP 2 Base](https://huggingface.co/google/siglip2-base-patch16-384)
tower frozen (`vision.freeze_tower`) and trains the new projection and box
head at `vision.head_lr` 1e-4. Set `vision.freeze_tower=false` to also tune
the tower at `vision.lr`. For a random-tower ablation, train the tower from
scratch at a higher rate in a separate run directory.

```sh
make train-encoder CONFIG=configs/train/ultrabert_siglip2.yaml GPUS=0,1 \
  ARGS="vision.pretrained=false vision.freeze_tower=false vision.lr=3e-4 run.out=runs/siglip2_scratch"
```

The fixed 384px grid uses Transformers' SiglipVisionModel. Full-frame
resizing preserves normalized xyxy coordinates. `vision.pool=2` averages
each 2x2 block of the 24x24 patch grid, so 144 projected tokens precede the
text in UltraBERT and count toward data.max_tokens. With all 576 patches
against a ~60-token question, UltraBERT-150M could not even memorize 64
training rows; pooled, it does. Use SDPA
with one row per forward. Text-only rows bypass vision entirely.

The existing shuffled-mask loss runs on every row. On annotated images
the gold option's contextual mask state conditions 16 learned queries over
the fused patch states. The box loss reads that mask state but does not
train it, so it cannot move the option scores. Hungarian matching pairs queries with targets using
objectness, L1 and generalized IoU. The row objective adds
`vision.box_weight * (BCE + 5 * L1 + 2 * (1 - GIoU))` to the decision loss. The
UltraBERT recipes use `vision.box_weight=0.1`: at 1.0 the box gradient
through the patch states outweighed the decision gradient and the decision
did not train.
Missing boxes skip localization. An explicit empty list trains background
only. Increase vision.queries for dense annotations. At most that many
targets can match per image.

Training logs decision_loss and box_loss averaged over all rows, plus
box_supervised (fraction of rows contributing box loss). The built-in
evaluation reports decision metrics. Use vision.box_weight=0 for the
starter or mixed recipe with no spatial labels.

## Train Qwen3 with SigLIP 2

Build `vision_mixed_grounded` once as above. The [decoder recipe](../configs/train/qwen3_siglip2.yaml)
uses pretrained Qwen3-0.6B with rank-16 LoRA at 1e-4. The pretrained
SigLIP 2 tower stays frozen; the projection and box head train at 1e-4.
Set `vision.freeze_tower=false` to tune the tower at `vision.lr`.
The 576 patches attend to each other in both directions while the text
stays causal (`vision.prefix_attention=bidirectional`, the default); set
`vision.prefix_attention=causal` to keep the plain causal mask.

```sh
make train-decoder CONFIG=configs/train/qwen3_siglip2.yaml GPUS=0

# Random-init SigLIP 2 ablation
make train-decoder CONFIG=configs/train/qwen3_siglip2.yaml GPUS=0 \
  ARGS="vision.pretrained=false vision.freeze_tower=false vision.lr=3e-4 run.out=runs/qwen3_siglip2_scratch"

# Larger dense Qwen3
make train-decoder CONFIG=configs/train/qwen3_siglip2.yaml GPUS=0,1 \
  ARGS="model.id=Qwen/Qwen3-4B run.out=runs/qwen3_4b"

# Full Qwen3 fine-tuning with a frozen reference copy
make train-decoder CONFIG=configs/train/qwen3_siglip2.yaml GPUS=0,1 \
  ARGS="model.finetune=full optim.lr=1e-5 run.out=runs/qwen3_full"
```

Use dense Qwen3 checkpoints. Qwen3.5 and Qwen-VL have different backbones.
The Make target selects DDP for `siglip2` recipes. For renamed configs set
`DECODER_ACCELERATE=ddp`. Each rank holds the complete model, so allow
extra memory for full fine-tuning. Text-only recipes keep their FSDP2 default.

Qwen3 reads the projected patches before the question. All answer paths
share one image encoding. The decision objective keeps the tree loss and
configured KL anchors. The reference sees the same patches without
gradients, using either the disabled adapter or a frozen language model.
On annotated images the hidden state at the closing bracket of the gold
answer conditions the same box queries and loss as UltraBERT. During
prediction the cached trie selects the answer first. A second language
pass reads that suffix with the existing patches to predict regions.

## Predict regions

Vision weights live under `model/vision` for full runs and
`adapter/vision` for LoRA. Pass the run directory to load either model.
LoRA also requires access to the original Qwen3 base model.
Keep the split folder available. If it moves, set model.image_root to
the new directory. Predictions condition on the selected option.

```python
from decision_models.data import storage
from decision_models.models.decoder import TrieDecoder
from decision_models.models.encoder import MaskedEncoder

model = TrieDecoder.for_inference("runs/qwen3_siglip2")
# For UltraBERT use model = MaskedEncoder.from_run("runs/ultrabert_siglip2")
rows = storage.load_examples(str(model.image_root), "eval")
image_row = next(r for r in rows if r.image is not None)
scores, regions = model.predict_boxes(image_row)
answer = image_row.options[int(scores.argmax())]
# Each row is normalized x1, y1, x2, y2 and objectness probability.
best = regions[regions[:, 4].argmax()]
```
