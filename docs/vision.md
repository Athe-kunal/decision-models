# Vision decisions

Build image decisions for the shared trainer with Python 3.11+ and the
project dependencies. Start with the Hub-only mix.

```sh
decision-models-build-vision --config configs/data/vision_starter.yaml
```

| Recipe under configs/data | Target | Inputs |
|---|---:|---|
| [vision_starter.yaml](../configs/data/vision_starter.yaml) | 10k | AI2D, ScienceQA-IMG and TextbookQA |
| [vision_mixed.yaml](../configs/data/vision_mixed.yaml) | 10k | Half existing text decisions, half starter images |
| [vision_grounded.yaml](../configs/data/vision_grounded.yaml) | 30k | Visual7W, binary VSR, GeoEvidence and weakly grounded VCR |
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
  sources.text.path=data/splits/reason_long_nimble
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

The Hub adapters stream pinned training splits. For grounded and joint
builds, stage these files first. Paths are relative to the working directory.

* [Visual-CoT](https://huggingface.co/datasets/deepcs233/Visual-CoT/tree/main/metadata)
  supplies visual7w_cot_train.jsonl and vsr_cot_train.jsonl. Put these under
  data/vision/visual_cot/metadata and extract the corresponding images.
  Set each images directory to the root for the record's image field.
* [GeoEvidence](https://huggingface.co/datasets/ronniejiangC/GeoEvidence-6K)
  needs train/metadata.jsonl and train/plain under data/vision/geo.
  Only use the plain view. The other views mark or crop to the answer.
* The joint recipe expects a **prepared** export of
  [SEM-TAB-FACTS](https://sites.google.com/view/sem-tab-facts) under
  data/vision/sem_tab_facts/train.jsonl. Render the training tables externally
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

For custom layouts, implement Adapter.decisions and optionally image and
context. The latter carries gold-independent region references such as VCR
object proposals. The builder handles image storage, deduplication, splits
and sampling. Use the registry argument for a private plugin or add an
instance to ADAPTERS for the CLI.

```python
from decision_models.data.vision import adapters, build


class Quiz(adapters.Adapter):
    """Reads a local two-choice quiz."""

    def decisions(self, row):
        """Yields the decision for the image in row["image"]."""
        yield adapters.Decision(row["prompt"], row["answers"], row["index"])


source = build.Source(adapter="quiz", weight=1, path="quiz/train.jsonl")
cfg = build.Build(out="data/splits/quiz", sources={"quiz": source})
build.build(cfg, {**adapters.ADAPTERS, "quiz": Quiz()})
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
from decision_models.data import storage
from decision_models.training import vision

root = "data/splits/vision_joint"
row = storage.load_examples(root, "train")[0]
target = vision.load(row, root)
if target is not None:
    pixels = target.image
    if target.boxes is not None:
        boxes = target.boxes  # gold supervision only
```

Pass the split root to the vision model and load pixels inside its loss
and scoring paths. Apply geometric transforms to boxes and pixels together.
Use row.image.context for object references. VCR rationale mentions
are weak supervision. Mask the localization loss when boxes are missing.
Existing text encoders ignore pixels. This data path does not implement
SigLIP, a box loss or a multimodal training entry point.
