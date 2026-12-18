"""A causal LM as a decision model: the prompt, the candidate trie, scoring.

Li & Wagle, LLM-as-Jev (arXiv 2610.02076v3, Sec. 3.2-3.4): the assistant
turn is prefilled with "Best answer: [" and option k is the token suffix
"k]". The suffixes of the K options form a trie; s_k sums the
log-probabilities along suffix k (Eq. 1). Training uses L_tree with KL
anchors to the starting model (decision_models.losses.trie).
"""

from collections.abc import Sequence
import copy
import dataclasses
import functools
import operator
import pathlib
import random
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import torch
from torch import nn

from decision_models import config
from decision_models.data import prompts
from decision_models.data import schema
from decision_models.models import base
from decision_models.models.vision import Prefix
from decision_models.models.vision import Vision
from decision_models.models.vision import regions

if TYPE_CHECKING:
    from peft import PeftModel
    from transformers import PreTrainedModel

ANSWER_PREFIX = "Best answer: ["
# The assistant turn up to the answer, as the Qwen3 chat template renders it
# with thinking off.
_TAIL = "<|im_start|>assistant\n<think>\n\n</think>\n\n" + ANSWER_PREFIX
OFF_PATH = 3  # Off-gold-path trie nodes sampled per training row (App. I).
# Written by decision-models-merge next to merged weights: base + adapter.
MERGED_MARKER = "merged_adapter.json"

Trie = dict[tuple[int, ...], list[int]]


@dataclasses.dataclass(frozen=True)
class TrieEncoding:
    """One row, teacher-forced: the prompt followed by the gold suffix.

    Attributes:
      input_ids: Prompt + gold suffix token ids.
      gold: Index of the gold option in the shown order.
      n_options: K.
      path: (position, legal tokens, gold token) at each gold-path node.
      reply: Position whose logits predict the reply's first token.
      off_path: (node, legal tokens) of sampled off-gold-path trie nodes
        (training only).
    """

    input_ids: list[int]
    gold: int
    n_options: int
    path: list[tuple[int, list[int], int]]
    reply: int
    off_path: list[tuple[list[int], list[int]]]

    @property
    def prompt(self) -> list[int]:
        """The prompt ids, up to and including "Best answer: [".."""
        return self.input_ids[: self.path[0][0] + 1]


# ---------------------------------------------------------------------------
# Prompt and trie.
# ---------------------------------------------------------------------------


def build_prompt(
    example: schema.Example, order: Sequence[int], tokenizer: Any
) -> tuple[str, list[tuple[int, int]]]:
    """Prompt text up to "Best answer: [", and each part's character range.

    Raises:
      ValueError: If the chat template's assistant turn is not `_TAIL`.
    """
    content, where = prompts.render_example(example, order, "decision")
    text = (
        tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        + ANSWER_PREFIX
    )
    if not text.endswith(_TAIL):
        raise ValueError("the chat template's assistant turn is not _TAIL")
    start = text.index(content)
    return text, [(start + a, start + b) for a, b in where]


def suffix_ids(tokenizer: Any, k: int) -> list[list[int]]:
    """Token ids of the suffixes "1]" .. "k]" after the answer prefix."""
    head = tokenizer(_TAIL, add_special_tokens=False)["input_ids"]
    out: list[list[int]] = []
    for i in range(1, k + 1):
        full = tokenizer(_TAIL + f"{i}]", add_special_tokens=False)["input_ids"]
        if full[: len(head)] != head:
            raise ValueError(f"suffix {i}] changes the prompt's tokens")
        out.append(full[len(head) :])
    return out


def build_trie(suffixes: Sequence[Sequence[int]]) -> Trie:
    """Each trie node (a prefix of a suffix) -> its legal next tokens, sorted.

    The root is (). Complete suffixes are leaves, not nodes.

    Raises:
      ValueError: If one suffix is a prefix of another.
    """
    nodes: dict[tuple[int, ...], set[int]] = {}
    for s in suffixes:
        for t in range(len(s)):
            nodes.setdefault(tuple(s[:t]), set()).add(s[t])
    if any(tuple(s) in nodes for s in suffixes):
        raise ValueError("the suffixes are not prefix-free")
    return {n: sorted(v) for n, v in nodes.items()}


@functools.cache
def candidates(tokenizer: Any, k: int) -> tuple[list[list[int]], Trie]:
    """`suffix_ids` and their trie, once per tokenizer and option count."""
    suffixes = suffix_ids(tokenizer, k)
    return suffixes, build_trie(suffixes)


@functools.cache
def _prefix_length(tokenizer: Any) -> int:
    """Number of tokens of ANSWER_PREFIX at the end of `_TAIL`."""
    full = tokenizer(_TAIL, add_special_tokens=False)["input_ids"]
    bare = tokenizer(_TAIL[: -len(ANSWER_PREFIX)], add_special_tokens=False)
    if full[: len(bare["input_ids"])] != bare["input_ids"]:
        raise ValueError("ANSWER_PREFIX changes the tokens before it")
    return len(full) - len(bare["input_ids"])


def encode(
    example: schema.Example, tokenizer: Any, rng: random.Random | None = None
) -> TrieEncoding:
    """Encodes a row for training (with `rng`) or scoring (without).

    With `rng` the options are shuffled and OFF_PATH off-gold trie nodes are
    sampled; without it the options stay in release order.
    """
    order = list(range(len(example.options)))
    if rng is not None:
        rng.shuffle(order)
    text, _ = build_prompt(example, order, tokenizer)
    prompt = tokenizer(text, add_special_tokens=False)["input_ids"]
    suffixes, nodes = candidates(tokenizer, len(order))
    gold = order.index(example.gold)
    s = suffixes[gold]
    path = [
        (len(prompt) - 1 + t, nodes[tuple(s[:t])], s[t]) for t in range(len(s))
    ]
    off_path: list[tuple[list[int], list[int]]] = []
    if rng is not None:
        on = {tuple(s[:t]) for t in range(len(s))}
        off = [n for n in nodes if n not in on]
        off_path = [
            (list(n), nodes[n])
            for n in rng.sample(off, min(OFF_PATH, len(off)))
        ]
    return TrieEncoding(
        input_ids=prompt + s,
        gold=gold,
        n_options=len(order),
        path=path,
        reply=len(prompt) - _prefix_length(tokenizer) - 1,
        off_path=off_path,
    )


def prompt_ids(example: schema.Example, tokenizer: Any) -> list[int]:
    """The prompt token ids up to "Best answer: [", options in release order."""
    return encode(example, tokenizer).prompt


# ---------------------------------------------------------------------------
# Scoring.
# ---------------------------------------------------------------------------


def read_trie(
    logp: dict[tuple[int, ...], torch.Tensor],
    suffixes: Sequence[Sequence[int]],
    nodes: Trie,
) -> torch.Tensor:
    """S [K] from each trie node's log-probabilities logp[node] [V] (Eq. 1)."""
    return torch.stack(
        [
            functools.reduce(
                operator.add, (logp[tuple(x[:t])][x[t]] for t in range(len(x)))
            )
            for x in suffixes
        ]
    )


def length_batches(
    lengths: Sequence[int], budget: int, max_rows: int
) -> list[list[int]]:
    """Row indices sorted by length, packed so rows x longest <= budget."""
    out: list[list[int]] = []
    for i in sorted(range(len(lengths)), key=lengths.__getitem__):
        if (
            out
            and len(out[-1]) < max_rows
            and (len(out[-1]) + 1) * lengths[i] <= budget
        ):
            out[-1].append(i)
        else:
            out.append([i])
    return out


def _select_cache(cache: Any, rows: torch.Tensor) -> Any:
    """A new KV cache holding the given batch rows; `cache` is unchanged."""
    new = copy.copy(cache)
    new.layers = []
    for layer in cache.layers:
        layer = copy.copy(layer)
        for name, value in vars(layer).items():
            if isinstance(value, (dict, list)):
                setattr(layer, name, copy.copy(value))
        layer.reorder_cache(rows)
        new.layers.append(layer)
    return new


def _prefix_mask(mask: torch.Tensor, size: int) -> torch.Tensor:
    """[B, 1, L, L] causal mask whose first `size` positions see each other.

    Padding keys stay hidden. Every row sees the patches, so none is empty.
    """
    n = mask.size(1)
    allow = torch.ones(n, n, dtype=torch.bool, device=mask.device).tril()
    allow[:size, :size] = True
    return (allow & mask.bool()[:, None, :])[:, None]


def _inputs(
    model: Any,
    ids: torch.Tensor,
    mask: torch.Tensor,
    prefix: Prefix | None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Model inputs and the 2D padding mask that positions are counted from.

    One image is shared across trie branches. Left padding is masked.
    """
    if prefix is None:
        return {"input_ids": ids, "attention_mask": mask}, mask
    tokens = model.get_input_embeddings()(ids)
    patches = prefix.patches.to(tokens.dtype).expand(len(ids), -1, -1)
    mask = torch.cat((mask.new_ones(patches.shape[:2]), mask), dim=1)
    attention = (
        _prefix_mask(mask, patches.size(1)) if prefix.bidirectional else mask
    )
    return {
        "inputs_embeds": torch.cat((patches, tokens), dim=1),
        "attention_mask": attention,
    }, mask


@torch.no_grad()
def score_batch(
    model: nn.Module,
    prompts_: Sequence[Sequence[int]],
    tokenizer: Any,
    ks: Sequence[int],
    device: torch.device | str,
    budget: int = 32768,
    max_rows: int = 64,
    return_mass: bool = False,
    prefix: Prefix | None = None,
) -> list[Any]:
    """S [K] for several prompts (with return_mass: (s, root legal mass)).

    One left-padded prefill of all prompts, then the trie's deeper nodes run
    per depth on copies of their prompts' KV caches, in bounded chunks.
    """
    n = max(map(len, prompts_))
    ids = torch.full(
        (len(prompts_), n), tokenizer.pad_token_id, dtype=torch.long
    )
    mask = torch.zeros_like(ids)
    for i, p in enumerate(prompts_):
        ids[i, n - len(p) :] = torch.tensor(p)
        mask[i, n - len(p) :] = 1
    ids, mask = ids.to(device), mask.to(device)  # [B, n]
    inputs, mask = _inputs(model, ids, mask, prefix)
    n = mask.size(1)
    out = model(
        **inputs,
        position_ids=(mask.cumsum(-1) - 1).clamp(min=0),
        use_cache=True,
        logits_to_keep=1,
    )
    root = torch.log_softmax(out.logits[:, -1].float(), -1)  # [B, V]
    logp: list[dict[tuple[int, ...], torch.Tensor]] = [{(): lp} for lp in root]
    tries = [candidates(tokenizer, k) for k in ks]
    depths: dict[int, list[tuple[int, tuple[int, ...]]]] = {}
    for i, (_, nodes) in enumerate(tries):
        for node in nodes:
            if node:
                depths.setdefault(len(node), []).append((i, node))
    length = mask.sum(-1)  # [B]
    step = max(1, min(max_rows, budget // n))
    for d, items in sorted(depths.items()):
        for c in range(0, len(items), step):
            chunk = items[c : c + step]
            rows = torch.tensor([i for i, _ in chunk], device=device)  # [M]
            o = model(
                input_ids=torch.tensor([x for _, x in chunk], device=device),
                attention_mask=torch.cat(
                    [mask[rows], mask.new_ones(len(chunk), d)], -1
                ),
                position_ids=length[rows, None]
                + torch.arange(d, device=device),
                past_key_values=_select_cache(out.past_key_values, rows),
                use_cache=True,
                logits_to_keep=1,
            )
            lps = torch.log_softmax(o.logits[:, -1].float(), -1)
            for (i, node), lp in zip(chunk, lps, strict=True):
                logp[i][node] = lp
    scores = [
        read_trie(lp, suffixes, nodes)
        for lp, (suffixes, nodes) in zip(logp, tries, strict=True)
    ]
    if not return_mass:
        return scores
    masses = [
        legal_mass(lp, nodes)
        for lp, (_, nodes) in zip(logp, tries, strict=True)
    ]
    return list(zip(scores, masses, strict=True))


def legal_mass(
    logp: dict[tuple[int, ...], torch.Tensor], nodes: Trie
) -> torch.Tensor:
    """Probability mass the root puts on the legal first tokens."""
    return logp[()][nodes[()]].exp().sum()


@functools.cache
def _tree_mask(
    tokenizer: Any, k: int
) -> tuple[list[tuple[int, ...]], torch.Tensor]:
    """The non-root trie nodes by depth, and their tree mask [q, q].

    Node i sees node j when j is a prefix of i, itself included.
    """
    _, nodes = candidates(tokenizer, k)
    inner = sorted((x for x in nodes if x), key=len)
    index = {x: i for i, x in enumerate(inner)}
    mask = torch.zeros(len(inner), len(inner), dtype=torch.bool)
    for i, x in enumerate(inner):
        for d in range(1, len(x) + 1):
            mask[i, index[x[:d]]] = True
    return inner, mask


@torch.no_grad()
def score_tree(
    model: nn.Module,
    prompt: Sequence[int],
    tokenizer: Any,
    k: int,
    device: torch.device | str,
) -> torch.Tensor:
    """S [K] for one prompt, with the whole trie read in one extra forward.

    The prompt is read once. Every non-root trie node then enters as one
    token at position len(prompt) + depth - 1, in a single forward on the
    prompt's KV cache, under a tree mask: a node attends to the prompt, its
    ancestors and itself. No cache is copied.
    """
    suffixes, nodes = candidates(tokenizer, k)
    n = len(prompt)
    out = model(
        input_ids=torch.tensor([list(prompt)], device=device),
        use_cache=True,
        logits_to_keep=1,
    )
    logp: dict[tuple[int, ...], torch.Tensor] = {
        (): torch.log_softmax(out.logits[0, -1].float(), -1)
    }
    inner, tree = _tree_mask(tokenizer, k)
    if inner:
        q = len(inner)
        mask = torch.cat([torch.ones(q, n, dtype=torch.bool), tree], 1)
        o = model(
            input_ids=torch.tensor([[x[-1] for x in inner]], device=device),
            attention_mask=mask.to(device)[None, None],
            position_ids=torch.tensor(
                [[n + len(x) - 1 for x in inner]], device=device
            ),
            past_key_values=out.past_key_values,
            use_cache=True,
        )
        rows = torch.log_softmax(o.logits[0].float(), -1)
        for x, row in zip(inner, rows, strict=True):
            logp[x] = row
    return read_trie(logp, suffixes, nodes)


def fuse(model: "PreTrainedModel | PeftModel") -> None:
    """Compiles each decoder layer (dynamic shapes) so its elementwise ops fuse.

    Eager RMSNorm, RoPE, SwiGLU and residual adds are about half of a packed
    ContextCite forward's GPU time (memory-bound kernels); fusing them makes
    it ~1.7x faster. Fused kernels round bf16 less often, so outputs change
    by no more than eager's own error against fp32. The first call compiles.
    """
    base_model = getattr(model, "model", model)
    for layer in cast(nn.ModuleList, base_model.layers):
        layer.compile(dynamic=True)


def batched_logits(
    model: nn.Module,
    seqs: Sequence[Sequence[int]],
    keep: Sequence[int],
    device: torch.device | str,
    pad: int,
    prefix: Prefix | None = None,
    ground: Vision | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Logits at positions `keep` of the first sequence, and every last logit.

    Sequences are left-padded. Returns [len(keep), V] and [S, V] in fp32
    plus optional [queries, 5] region predictions for the first sequence.
    """
    n = max(len(x) for x in seqs)
    ids = torch.full((len(seqs), n), pad, dtype=torch.long)
    mask = torch.zeros((len(seqs), n), dtype=torch.long)
    for i, x in enumerate(seqs):
        ids[i, n - len(x) :] = torch.tensor(x)
        mask[i, n - len(x) :] = 1
    ids, mask = ids.to(device), mask.to(device)
    inputs, mask = _inputs(model, ids, mask, prefix)
    n = mask.size(1)
    at = torch.tensor(
        [n - len(seqs[0]) + p for p in keep] + [n - 1], device=device
    )
    kwargs: dict[str, Any] = dict(
        **inputs,
        position_ids=(mask.cumsum(-1) - 1).clamp(min=0),
        use_cache=False,
    )
    pred = None
    if ground is None:
        logits = model(**kwargs, logits_to_keep=at).logits
    else:
        # Read just the final Qwen3 layer. Row zero ends in the gold "]".
        # LoRA layers live inside the same backbone.
        lm = (
            cast(Any, model).get_base_model()
            if hasattr(model, "get_base_model")
            else model
        )
        hidden = lm.model(**kwargs).last_hidden_state
        logits = lm.lm_head(hidden[:, at])
        pred = ground.predict(hidden[0, : ground.tokens], hidden[0, -1])
    return logits[0, :-1].float(), logits[:, -1].float(), pred


# ---------------------------------------------------------------------------
# Loading.
# ---------------------------------------------------------------------------


def load_base(
    model_id: str, dtype: torch.dtype = torch.bfloat16
) -> "PreTrainedModel":
    """The base LLM on the CPU (Qwen3.5 uses its multimodal class).

    Args:
      model_id: Hugging Face id or local path.
      dtype: bf16 by default; fp32 for full fine-tuning, since bf16 weights
        round away AdamW updates of lr ~ 1e-5.
    """
    import transformers

    cls = (
        transformers.Qwen3_5ForConditionalGeneration
        if "Qwen3.5" in model_id
        else transformers.AutoModelForCausalLM
    )
    return cls.from_pretrained(
        model_id, dtype=dtype, attn_implementation="sdpa"
    )


def add_lora(model: "PreTrainedModel", rank: int = 16) -> "PeftModel":
    """A fresh LoRA adapter on the decoder layers' linear modules."""
    import peft

    targets = [
        name
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear)
        and ".layers." in name
        and "visual" not in name
    ]
    return peft.get_peft_model(
        model,
        peft.LoraConfig(
            r=rank,
            lora_alpha=2 * rank,
            lora_dropout=0.0,
            target_modules=targets,
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )


class VisualDecoder(nn.Module):
    """Keeps the trainable tower, Qwen3 and region head in one DDP forward."""

    def __init__(self, lm: Any, tower: Vision) -> None:
        super().__init__()
        self.lm = lm
        self.vision = tower

    def forward(
        self,
        ex: TrieEncoding,
        pad: int,
        reference: nn.Module | None,
        pixels: torch.Tensor | None,
        supervised: bool,
    ) -> dict[str, torch.Tensor]:
        """Shares the projected patches with the no-grad KL reference."""
        from decision_models.losses import trie

        prefix = self.vision.prefix(pixels) if pixels is not None else None
        terms = trie.compute(
            self.lm,
            ex,
            next(self.parameters()).device,
            pad,
            reference,
            prefix,
            self.vision if supervised else None,
        )
        return dict(terms.items())


class TrieDecoder(base.DecisionModel):
    """A causal LM that answers by the option-number trie.

    Attributes:
      reference: p0 for the KL anchors in full fine-tuning (a frozen copy of
        the base model); None for LoRA, whose p0 is the adapter disabled.
      settings: The model config (batching and fine-tuning mode).
      objective: The loss config (training only).
    """

    row_order = "decoder"

    def __init__(
        self,
        network: nn.Module,
        tokenizer: Any,
        device: str | torch.device,
        settings: config.DecoderModelConfig,
        objective: config.TrieObjectiveConfig | None = None,
        reference: nn.Module | None = None,
    ) -> None:
        super().__init__(network, tokenizer, device)
        self.settings = settings
        self.objective = objective or config.TrieObjectiveConfig()
        self.reference = reference

    @property
    def unwrapped(self) -> "PreTrainedModel | PeftModel":
        """The language model, including any LoRA adapters."""
        network = super().unwrapped
        return cast(
            "PreTrainedModel | PeftModel",
            network.lm if isinstance(network, VisualDecoder) else network,
        )

    @property
    def vision(self) -> Vision | None:
        """The optional image tower."""
        network = super().unwrapped
        return network.vision if isinstance(network, VisualDecoder) else None

    def _pixels(self, row: schema.Example) -> torch.Tensor | None:
        if row.image is None:
            return None
        tower = self.vision
        if tower is None:
            raise ValueError("Image rows require vision.id")
        return tower.read(row.image)

    @classmethod
    def for_training(
        cls, cfg: config.DecoderTrainConfig, device: torch.device
    ) -> "TrieDecoder":
        """The base model prepared for LoRA or full fine-tuning."""
        import transformers

        settings, objective = cfg.model, cfg.objective
        tokenizer = transformers.AutoTokenizer.from_pretrained(settings.id)
        reference = None
        if settings.finetune == "full":
            network = load_base(settings.id, dtype=torch.float32)
            reference = load_base(settings.id).to(device).eval()
            reference.config.use_cache = False
            reference.requires_grad_(False)
        else:
            network = load_base(settings.id)
        network.config.use_cache = False
        if settings.finetune == "lora":
            network = add_lora(network, settings.lora_rank)
            network.enable_input_require_grads()
        if settings.gradient_checkpointing:
            network.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        result = cls(network, tokenizer, device, settings, objective, reference)
        if cfg.vision.id:
            if network.config.model_type != "qwen3":
                raise ValueError("SigLIP decoder training requires Qwen3")
            tower = Vision(cfg.vision, network.config.hidden_size)
            if settings.gradient_checkpointing:
                tower.tower.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            result.network = VisualDecoder(network, tower)
        return result

    @classmethod
    def for_inference(
        cls,
        path: str,
        adapter: str | None = None,
        device: str | torch.device | None = None,
        merge: bool = True,
    ) -> "TrieDecoder":
        """Loads a run directory, or a model and optional LoRA adapter.

        Args:
          path: Run directory, Hub id or local model directory.
          adapter: A saved LoRA adapter on top of `path`.
          device: Where to put it (default: base.default_device()).
          merge: Merge the adapter into the weights.

        Raises:
          ValueError: If `path` already has an adapter merged in (written by
            decision-models-merge) and `adapter` is given again.
        """
        import peft
        import transformers

        run = pathlib.Path(path)
        if (
            (run / "config.yaml").is_file()
            and adapter is None
            and not (run / "config.json").exists()
        ):
            cfg = config.load(config.DecoderTrainConfig, run / "config.yaml")
            if cfg.model.finetune == "lora":
                path, adapter = cfg.model.id, str(run / "adapter")
            else:
                path = str(run / "model")
        marker = pathlib.Path(path) / MERGED_MARKER
        if adapter is not None and marker.exists():
            raise ValueError(
                f"{path} already has an adapter merged in ({marker}); drop "
                f"adapter={adapter} or load the base model"
            )
        device = device or base.default_device()
        tokenizer = transformers.AutoTokenizer.from_pretrained(path)
        network = load_base(path).to(device)
        if adapter is not None:
            network = peft.PeftModel.from_pretrained(network, adapter)
            if merge:
                network = network.merge_and_unload()
        settings = config.DecoderModelConfig(id=path)
        result = cls(network.eval(), tokenizer, device, settings)
        checkpoint = pathlib.Path(adapter or path)
        if (checkpoint / "vision").is_dir():
            folder = checkpoint.parent
            if folder.name == "checkpoints":
                folder = folder.parent
            cfg = config.load(config.DecoderTrainConfig, folder / "config.yaml")
            tower = Vision(
                cfg.vision, network.config.hidden_size, checkpoint / "vision"
            )
            result.network = VisualDecoder(network, tower.to(device)).eval()
        return result

    @property
    def checkpoint_name(self) -> str:
        """The checkpoint folder: "adapter" (LoRA) or "model" (full)."""
        return "adapter" if self.settings.finetune == "lora" else "model"

    def encode(
        self, example: schema.Example, rng: random.Random | None = None
    ) -> TrieEncoding:
        """`encode` with this model's tokenizer."""
        return encode(example, self.tokenizer, rng)

    def num_tokens(self, example: schema.Example) -> int:
        """Prompt + gold suffix tokens."""
        length = len(self.encode(example).input_ids)
        if example.image is None:
            return length
        if self.vision is None:
            raise ValueError("Image rows require vision.id")
        return length + self.vision.tokens

    def score(self, examples: Sequence[schema.Example]) -> list[torch.Tensor]:
        """S [K] per example, in length-sorted padded batches."""
        return [s for s, _ in self.score_with_mass(examples)]

    def score_with_mass(
        self, examples: Sequence[schema.Example]
    ) -> list[tuple[torch.Tensor, float | None]]:
        """(s [K], root legal mass) per example.

        The legal mass is the probability the model puts on a valid first
        answer token; the KL anchor L_mass keeps it near the base model's.
        """
        model = self.unwrapped
        fp32 = next(model.parameters()).dtype == torch.float32
        autocast = torch.autocast(
            self.device.type, dtype=torch.bfloat16, enabled=fp32
        )
        prompts_ = [prompt_ids(e, self.tokenizer) for e in examples]
        out: list[tuple[torch.Tensor, float | None]] = [
            (torch.empty(0), 0.0)
        ] * len(examples)
        budget, rows = self.settings.batch_tokens, self.settings.batch_rows
        progress = base.Progress(len(examples))
        with autocast, torch.no_grad():
            text = []
            for i, example in enumerate(examples):
                if example.image is None:
                    text.append(i)
                    continue
                scores, mass, _ = self._image_scores(example, prompts_[i])
                out[i] = (scores.cpu(), float(mass))
                progress.update(1)
            for indices in length_batches(
                [len(prompts_[i]) for i in text], budget, rows
            ):
                batch = [text[i] for i in indices]
                scored = score_batch(
                    model,
                    [prompts_[i] for i in batch],
                    self.tokenizer,
                    [len(examples[i].options) for i in batch],
                    self.device,
                    budget,
                    rows,
                    return_mass=True,
                )
                for i, (s, mass) in zip(batch, scored, strict=True):
                    out[i] = (s.cpu(), float(mass))
                progress.update(len(batch))
        return out

    def _image_scores(
        self, row: schema.Example, prompt: list[int]
    ) -> tuple[torch.Tensor, torch.Tensor, Prefix]:
        """Prefills the visual prompt once for all candidate paths."""
        pixels = self._pixels(row)
        tower = self.vision
        if tower is None or pixels is None:
            raise ValueError("Expected an image and a SigLIP checkpoint")
        prefix = tower.prefix(pixels)
        scores, mass = score_batch(
            self.unwrapped,
            [prompt],
            self.tokenizer,
            [len(row.options)],
            self.device,
            self.settings.batch_tokens,
            self.settings.batch_rows,
            return_mass=True,
            prefix=prefix,
        )[0]
        return scores, mass, prefix

    @torch.no_grad()
    def predict_boxes(
        self, example: schema.Example
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Grounds the predicted suffix without reading the answer label."""
        prompt = prompt_ids(example, self.tokenizer)
        with torch.autocast(
            self.device.type,
            dtype=torch.bfloat16,
            enabled=next(self.unwrapped.parameters()).dtype == torch.float32,
        ):
            scores, _, prefix = self._image_scores(example, prompt)
            paths, _ = candidates(self.tokenizer, len(example.options))
            _, _, pred = batched_logits(
                self.unwrapped,
                [prompt + paths[int(scores.argmax())]],
                [],
                self.device,
                self.tokenizer.pad_token_id,
                prefix,
                self.vision,
            )
        assert pred is not None
        return scores, regions(pred)

    @torch.no_grad()
    def generate_answer(
        self, example: schema.Example
    ) -> tuple[str, int | None]:
        """Unguided greedy text after "Best answer: [", and the option it names.

        Generation stops at "]" (or the longest suffix). Returns the text and
        the 0-based option it names, or None if it is not a valid "k]".
        """
        import re

        tok = self.tokenizer
        prompt = prompt_ids(example, tok)
        k = len(example.options)
        longest = max(map(len, candidates(tok, k)[0]))
        stop = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
        lm = self.unwrapped
        ids_in = torch.tensor([prompt], device=self.device)
        pixels = self._pixels(example)
        prefix = (
            self.vision.prefix(pixels)
            if pixels is not None and self.vision is not None
            else None
        )
        # A hand-rolled greedy loop: `generate` cannot extend the 4D mask of
        # a bidirectional image prefix. Only the prefill needs that mask.
        inputs, mask = _inputs(lm, ids_in, torch.ones_like(ids_in), prefix)
        n = mask.size(1)
        out = lm(
            **inputs,
            position_ids=torch.arange(n, device=self.device)[None],
            use_cache=True,
            logits_to_keep=1,
        )
        new: list[int] = []
        for _ in range(longest):
            token = int(out.logits[0, -1].argmax())
            if token in stop:
                break
            new.append(token)
            if "]" in tok.decode(new):
                break
            out = lm(
                input_ids=torch.tensor([[token]], device=self.device),
                attention_mask=mask.new_ones(1, n + len(new)),
                position_ids=torch.tensor(
                    [[n + len(new) - 1]], device=self.device
                ),
                past_key_values=out.past_key_values,
                use_cache=True,
                logits_to_keep=1,
            )
        text = tok.decode(new)
        match = re.match(r"(\d+)\]", text)
        if match and 1 <= int(match.group(1)) <= k:
            return text, int(match.group(1)) - 1
        return text, None

    def loss(
        self, example: schema.Example, rng: random.Random
    ) -> base.LossOutput:
        """Tree and KL losses plus optional matched evidence boxes."""
        from decision_models.losses import trie

        ex = self.encode(example, rng)
        pad = self.tokenizer.pad_token_id
        tower = self.vision
        pixels = self._pixels(example)
        if tower is not None:
            supervised = bool(
                tower.cfg.box_weight
                and example.image
                and example.image.boxes is not None
            )
            terms = self.network(ex, pad, self.reference, pixels, supervised)
        else:
            terms = trie.compute(
                self.network, ex, self.device, pad, self.reference
            )
        total = terms["tree"] + self.objective.lam * sum(
            (terms[k] for k in self.objective.anchors),
            start=torch.zeros((), device=self.device),
        )
        pred = terms.pop("boxes", None) if tower is not None else None
        logs = {k: v.detach() for k, v in terms.items()}
        if tower is not None:
            return tower.objective(total, logs, example.image, pred)
        return base.LossOutput(total, logs)

    def save(self, path: pathlib.Path, accelerator: Any) -> None:
        """The LoRA adapter, or (full fine-tuning) a bf16 model + tokenizer."""
        tower = self.vision
        if tower is not None and accelerator.is_main_process:
            tower.save(path / "vision")
        network = self.unwrapped
        if self.settings.finetune == "lora":
            from torch.distributed.tensor import DTensor

            state = {
                k: (v.full_tensor() if isinstance(v, DTensor) else v).cpu()
                for k, v in network.state_dict().items()
                if "lora_" in k
            }
            network.save_pretrained(
                str(path),
                state_dict=state,
                is_main_process=accelerator.is_main_process,
            )
            return
        self.checkpoint_barrier(accelerator)
        if accelerator.is_main_process:
            # A bf16 copy: casting the model would round its fp32 weights.
            state = {
                k: v.detach().to(torch.bfloat16)
                for k, v in network.state_dict().items()
            }
            network.save_pretrained(str(path), state_dict=state)
            self.tokenizer.save_pretrained(path)
