# decision-models

[📝 **Blog post:** ](https://athe-kunal.github.io/decision-models/blog/) · [ 📚 **Docs:** ](https://athe-kunal.github.io/decision-models/)

🤗 **Dataset** (training mixture, held-out rows and evidence labels): [Athekunal/llm-jev-reason-long](https://huggingface.co/datasets/Athekunal/llm-jev-reason-long)

**Encoder checkpoints** (UltraBERT-380M, Apache-2.0):

- 🤗 Softmax, "yes" (with evidence head): [Athekunal/ultrabert-jev-380m-softmax-yes](https://huggingface.co/Athekunal/ultrabert-jev-380m-softmax-yes)
- 🤗 Softmax, "yes" − "no": [Athekunal/ultrabert-jev-380m-softmax-yesno](https://huggingface.co/Athekunal/ultrabert-jev-380m-softmax-yesno)
- 🤗 Sigmoid-norm (with evidence head): [Athekunal/ultrabert-jev-380m-sigmoid-norm](https://huggingface.co/Athekunal/ultrabert-jev-380m-sigmoid-norm)
- 🤗 Sqrt-softplus: [Athekunal/ultrabert-jev-380m-sqrt-softplus](https://huggingface.co/Athekunal/ultrabert-jev-380m-sqrt-softplus)

**Decoder checkpoints** (LLM-as-Jev, trained for one epoch):

- 🤗 Qwen3-0.6B: [Athekunal/llm-jev-qwen3-0.6b](https://huggingface.co/Athekunal/llm-jev-qwen3-0.6b)
- 🤗 Qwen3-4B: [Athekunal/llm-jev-qwen3-4b](https://huggingface.co/Athekunal/llm-jev-qwen3-4b)

Models that answer a question about a document by choosing one of its options, in a single scoring pass, and that show the sentences behind the choice.

Two families share one interface, `DecisionModel` (`decision_models/models/base.py`): `score(rows) -> s [K]`, `loss(row)`, `save(...)`. Training, evaluation, the benchmarks, ContextCite and the server are written against it, so they work for both.

| family | class | option k is scored by | training loss |
|---|---|---|---|
| decoder | `TrieDecoder` | log-probability of "k]" after "Best answer: [" (a candidate trie; LLM-as-Jev, arXiv 2610.02076v3) | L_tree + KL anchors |
| encoder | `MaskedEncoder` | MLM logit of " yes" (minus " no") at the mask in front of option k | softmax, sigmoid-norm or sqrt-softplus |

## JevBench

The six checkpoints above on the 231 public JevBench items (v1.4.2.2, pinned in `data/sources/download.py`), as rendered by `evaluation/benchmarks.py`:

```bash
decision-models-benchmarks --config configs/evaluate/benchmarks.yaml \
    model.kind=encoder model.path=<run dir> "benchmarks=[jevbench]" out=<dir>
```

An item is correct when the highest-scored option is the gold one. One standard error is about 3.2 points, so only Qwen3-4B's lead is clear; ranks 2–6 are within noise. JevBench is English-only, so there is no per-language split; the families below are its task types.

![JevBench overall accuracy](docs/assets/jevbench/overall.png)

![JevBench accuracy by tier](docs/assets/jevbench/tiers.png)

| Rank | Model | Accuracy | Easy (48) | Original (72) | Hard (111) | ECE ↓ |
|---|---|---|---|---|---|---|
| 1 | Qwen3-4B (LoRA) | **70.6** | 100 | **87.5** | **46.8** | **6.8** |
| 2 | UltraBERT sqrt-softplus | 61.9 | 100 | 69.4 | 40.5 | 23.0 |
| 3 | UltraBERT softmax yes−no | 61.5 | 100 | 65.3 | 42.3 | 9.6 |
| 4 | Qwen3-0.6B (LoRA) | 59.3 | 97.9 | 63.9 | 39.6 | 9.0 |
| 5 | UltraBERT sigmoid-norm | 58.4 | 100 | 61.1 | 38.7 | 13.7 |
| 6 | UltraBERT softmax yes | 58.0 | 100 | 65.3 | 35.1 | 13.2 |

![JevBench accuracy by task family](docs/assets/jevbench/families.png)

Accuracy (%) by family; families have 5–19 items, so read them as rough. Chance is the mean of 1/K over the family's items.

| Family | n | Chance | Q-4B | Q-0.6B | UB sqrt | UB yes−no | UB sig | UB yes |
|---|---|---|---|---|---|---|---|---|
| easy (extraction, fact, intent, tool) | 48 | 20–50 | 100 | 98 | 100 | 100 | 100 | 100 |
| original/routing | 12 | 17 | 100 | 58 | 75 | 67 | 42 | 92 |
| original/extraction | 12 | 25 | 100 | 75 | 75 | 58 | 58 | 58 |
| original/ordinal | 12 | 25 | 100 | 83 | 83 | 83 | 83 | 83 |
| original/intent | 12 | 20 | 83 | 75 | 75 | 83 | 75 | 75 |
| original/policy | 12 | 50 | 75 | 50 | 58 | 50 | 50 | 50 |
| original/adequacy | 12 | 50 | 67 | 42 | 50 | 50 | 58 | 33 |
| hard/long_policy | 19 | 30 | 42 | 37 | 32 | **63** | 37 | 32 |
| hard/multi_hop | 18 | 25 | 33 | 28 | 39 | 39 | **44** | 39 |
| hard/judge_hard | 17 | 50 | **59** | 47 | 41 | 41 | 41 | 41 |
| hard/temporal_numeric | 15 | 31 | 27 | 20 | 27 | **40** | 27 | 20 |
| hard/probability | 10 | 38 | 30 | 40 | 40 | 30 | 30 | 30 |
| hard/trap | 8 | 38 | **88** | 75 | 75 | 38 | 38 | 38 |
| hard/ambiguous | 7 | 32 | 57 | 29 | 14 | 29 | 43 | 57 |
| hard/adversarial | 6 | 33 | 50 | 67 | 50 | 33 | 50 | 33 |
| hard/tradeoff | 6 | 31 | 33 | 17 | 50 | 33 | 33 | 33 |
| hard/routing_hard | 5 | 20 | **100** | 80 | 80 | 60 | 60 | 40 |

The probability family is meant to be scored on the full distribution; here it is scored by the top option only. These numbers are not comparable with the [live board](https://benchmarkheaven.com/jev-models), which ranks by chance-corrected Intelligence and Calibration and includes sealed items that are not public.

## Setup

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Clone the repo and install it:

```bash
git clone https://github.com/Athe-kunal/decision-models.git
cd decision-models
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e .
```

Or point uv at the source and install `src/decision_models` without a checkout:

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install "git+https://github.com/Athe-kunal/decision-models.git"
```

Python 3.11+, a CUDA GPU for training. FlashAttention-2 is fetched from the Hugging Face Hub on first use.

Or in Docker ([guide](docs/docker.md)): `make docker-build TARGET=encoder` (or `decoder`, `qwen35`), then `make docker-run TARGET=encoder`.

## Quickstart

`make data                                                                  # build the training mix`<br>
`make train-encoder CONFIG=`[`configs/train/ultrabert_380m_sigmoid_norm.yaml`](https://github.com/Athe-kunal/decision-models/blob/main/configs/train/ultrabert_380m_sigmoid_norm.yaml)` GPUS=0`<br>
`make train-decoder CONFIG=`[`configs/train/qwen3_0.6b_lora.yaml`](https://github.com/Athe-kunal/decision-models/blob/main/configs/train/qwen3_0.6b_lora.yaml)` GPUS=0,1,2,3`<br>
`scripts/evaluate.sh encoder runs/ultrabert_380m_lr1.5e-5_sigmoidnorm 0`<br>
`decision-models-serve model.kind=encoder model.path=runs/ultrabert_380m_lr1.5e-5_sigmoidnorm   # http://127.0.0.1:8767/`

```python
from decision_models import config, models
from decision_models.data import storage

model = models.load(config.ModelRef(kind="decoder", path="Athekunal/llm-jev-qwen3-0.6b"))
rows = storage.load_examples("Athekunal/llm-jev-reason-long", split="eval")[:8]
choices = [int(s.argmax()) for s in model.score(rows)]
```

Every command takes `--config file.yaml` plus `key=value` overrides, checked against the dataclass schemas in `decision_models/config.py`.

## Docs

- [Data](docs/data.md): build the mix, load it, bring your own data
- [Training](docs/training.md): encoder recipes, decoder (LoRA / full), evaluation
- [Inference](docs/inference.md): predict, local server, SGLang, LoRA merge
- [Citations and evidence](docs/citation.md): ContextCite (one-pass for decoders), the evidence head, span labels
- [Docker](docs/docker.md): images for encoder, decoder and Qwen3.5 training, GPU generations

## Commands

| command | what |
|---|---|
| `decision-models-build-data` | build the training mix |
| `decision-models-train-encoder` / `-train-decoder` | train (run under `accelerate launch`; see `make train-*`, `scripts/train.sh`) |
| `decision-models-evaluate` / `-benchmarks` | held-out split / external benchmarks |
| `decision-models-train-evidence` | evidence head on a frozen encoder |
| `decision-models-spans` | best-of-N evidence labels from a vLLM server |
| `decision-models-predict` | decisions for a split, optional ContextCite |
| `decision-models-serve` | local web page to try a model |
| `decision-models-cite-eval` | ContextCite against gold spans |
| `decision-models-sglang` / `-merge` | SGLang client / LoRA merge |

## Layout

```
src/decision_models/
  config.py      typed configs (OmegaConf)
  data/          Example schema, sources, prompts, sampling, build pipeline
  models/        DecisionModel; TrieDecoder; MaskedEncoder; FlashAttention-2 packing
  losses/        trie loss + KL anchors; encoder recipes
  training/      one Accelerate trainer, decoder and encoder entry points
  evaluation/    held-out split and benchmarks
  citation/      ContextCite: by deletion (any model), one-pass packed (decoders), evaluation
  evidence/      sentences, metrics, evidence head, span labels
  inference/     predict, local server, SGLang client, LoRA merge
  profiling/     training-step profiler
analysis/        paper measurements (not installed)
blogs/           the blog (React; `make blog`)
configs/  scripts/  docs/  tests/
```

## Citation

If you use this repository, please cite:

```bibtex
@misc{mohapatra2026decisionmodels,
  author = {Mohapatra, Astarag},
  title = {decision-models},
  year = {2026},
  url = {https://github.com/Athe-kunal/decision-models},
}
```

## Development

```bash
make test     # CPU, tiny random models, no downloads
make lint     # ruff, Google style
```

## Releases

The checkpoints and dataset are listed at the top. `scripts/release_encoders.py` builds (and with `--upload` pushes) the UltraBERT releases.

The paper's LaTeX sources are on the `ultrabert` branch.
