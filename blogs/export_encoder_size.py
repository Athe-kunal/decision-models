"""Exports the encoder-size section: UltraBERT-150M against UltraBERT-380M, and JevBench.

UltraBERT-380M: the paper's numbers, from blogs/data/encoder.json (run
export_encoder.py first). UltraBERT-150M: runs/ultrabert_150m_sweep/<recipe>_lr<lr>/
(eval_final.json is dev, eval_test.json test, eval_benchmarks_final.json the
external benchmarks). JevBench: runs/jevbench/<model>.items.jsonl, one line per
public item with the model's prediction and probabilities.

Usage:
  .venv/bin/python blogs/export_encoder_size.py
"""

import json
import pathlib

from decision_models.data.sources import download

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "blogs" / "data" / "encoder_size.json"
SWEEP = ROOT / "runs" / "ultrabert_150m_sweep"
JEV = ROOT / "runs" / "jevbench"
LR = "1.5e-5"  # chosen on dev by the mean over recipes
LRS = ("0.8e-5", "1.5e-5", "3e-5", "5e-5")
EXTERNAL = ("boolq", "mmlu", "mmlu_pro", "arc_challenge", "winogrande", "sciq")
# encoder.json key -> (150M sweep name, JevBench file stem)
RECIPES = {
    "ub_list": ("softmax_yes", "softmax-yes"),
    "ub_yesno": ("softmax_yesno", "softmax-yesno"),
    "ub_sig": ("sigmoid_norm", "sigmoid-norm"),
    "ub_sqrt": ("sqrt_softplus", "sqrt-softplus"),
}
HF = "https://huggingface.co/Athekunal/ultrabert-jev-150m-"
TIERS = ("easy", "original", "hard")


def _json(path: pathlib.Path) -> dict:
    return json.loads(path.read_text())


def _items(stem: str) -> list[dict]:
    with open(JEV / f"{stem}.items.jsonl") as f:
        return [json.loads(line) for line in f]


def _acc(rows: list[dict]) -> float:
    return sum(r["correct"] for r in rows) / len(rows)


def jevbench(stem: str) -> dict:
    """Accuracy overall and per tier."""
    rows = _items(stem)
    out = {"all": _acc(rows)}
    for t in TIERS:
        out[t] = _acc([r for r in rows if r["tier"] == t])
    return out


def small(name: str) -> dict:
    run = SWEEP / f"{name}_lr{LR}"
    test = _json(run / "eval_test.json")
    bench = _json(run / "eval_benchmarks_final.json")
    return {
        "dev": _json(run / "eval_final.json")["ALL"]["accuracy"],
        "test": test["ALL"]["accuracy"],
        "ext": sum(bench[b]["accuracy"] for b in EXTERNAL) / len(EXTERNAL),
        "per_dataset": {k: v["accuracy"] for k, v in test.items() if k != "ALL"},
    }


def main() -> None:
    enc = _json(ROOT / "blogs" / "data" / "encoder.json")
    big = {r["key"]: r for r in enc["recipes"]}
    recipes = []
    for key, (name, stem) in RECIPES.items():
        b = big[key]
        recipes.append({
            "key": key,
            "label": b["label"],
            "hf": HF + stem,
            "small": small(name) | {"jev": jevbench(f"ub150-{stem}")["all"]},
            "big": {k: b[k] for k in ("dev", "test", "ext", "per_dataset")}
            | {"jev": jevbench(f"ub-{stem}")["all"]},
            "sweep": {
                lr: _json(SWEEP / f"{name}_lr{lr}" / "eval_final.json")["ALL"]["accuracy"]
                for lr in LRS
            },
        })
    models = [("qwen3-4b", "Qwen3-4B, LoRA", "dec"), ("qwen3-0.6b", "Qwen3-0.6B, LoRA", "dec")]
    for key, (_, stem) in RECIPES.items():
        label = big[key]["label"]
        models += [(f"ub-{stem}", f"UB-380M · {label}", "big"), (f"ub150-{stem}", f"UB-150M · {label}", "small")]
    counts = {}
    for t in TIERS:
        with open(download.benchmark_path("jevbench", f"{t}.jsonl")) as f:
            counts[t] = sum(1 for _ in f)
    out = {
        "datasets": enc["datasets"],
        "lr": LR,
        "lrs": list(LRS),
        "recipes": recipes,
        "decoder": enc["decoder"],
        "jevbench": {
            "counts": counts,
            "models": [{"id": m, "label": lab, "family": fam} | jevbench(m) for m, lab, fam in models],
        },
    }
    OUT.write_text(json.dumps(out, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
