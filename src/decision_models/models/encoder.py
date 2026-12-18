"""A masked-language-model encoder as a decision model: one mask per option.

The prompt (prompts/<format.template>.j2) puts the tokenizer's mask
token in front of every option; s_k is the MLM logit of the verbalizer
(format.yes_token), minus that of format.no_token if set, at option k's
mask. One forward pass, no trie, no chat template.

Works for any transformers MLM whose forward is
`decoder(head(model(...).last_hidden_state))`: UltraBERT and ModernBERT are.
Logits are computed only at the K mask positions.
"""

from collections.abc import Sequence
import dataclasses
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
from decision_models.data.vision import open_image
from decision_models.losses import boxes
from decision_models.losses import option
from decision_models.models import base
from decision_models.models import flash_attention
from decision_models.models.vision import Vision

if TYPE_CHECKING:
    from transformers import PreTrainedModel

CharRange = tuple[int, int, int]  # (part, start, end) in that part's text.


@dataclasses.dataclass(frozen=True)
class MaskEncoding:
    """One encoded row.

    Attributes:
      input_ids: Token ids, with the tokenizer's special tokens.
      masks: masks[k] is the position of the mask of shown option k.
      gold: Index of the gold option among the shown options.
      order: order[k] is the release index of shown option k.
      image: Optional reference. Pixels are loaded just before the forward.
    """

    input_ids: list[int]
    masks: list[int]
    gold: int
    order: list[int]
    image: schema.ImageRef | None = None

    @property
    def n_options(self) -> int:
        """K."""
        return len(self.order)


def _single_token(tokenizer: Any, text: str) -> int:
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) != 1:
        raise ValueError(f"verbalizer {text!r} is {len(ids)} tokens: {ids}")
    return ids[0]


def verbalizer_ids(
    tokenizer: Any, fmt: config.FormatConfig
) -> tuple[int, int | None]:
    """Token ids of fmt.yes_token and fmt.no_token (None if unset)."""
    no = (
        None if fmt.no_token is None else _single_token(tokenizer, fmt.no_token)
    )
    return _single_token(tokenizer, fmt.yes_token), no


def instruction_words(fmt: config.FormatConfig) -> tuple[str, str]:
    """The (positive, negative) words the instruction names, unpadded."""
    negative = fmt.no_word or fmt.no_token or " no"
    return fmt.yes_token.strip(), negative.strip()


def build_prompt(
    example: schema.Example,
    order: Sequence[int],
    tokenizer: Any,
    fmt: config.FormatConfig,
) -> tuple[str, list[tuple[int, int]]]:
    """Prompt text with one mask per option, and each part's character range.

    Raises:
      ValueError: If the tokenizer has no mask token.
    """
    if tokenizer.mask_token is None:
        raise ValueError("the tokenizer has no mask token")
    yes_word, no_word = instruction_words(fmt)
    return prompts.render_example(
        example,
        order,
        fmt.template,
        mask=tokenizer.mask_token,
        yes_word=yes_word,
        no_word=no_word,
    )


def encode_order(
    example: schema.Example,
    order: Sequence[int],
    tokenizer: Any,
    fmt: config.FormatConfig,
) -> MaskEncoding:
    """Encodes a row with its options shown in `order`.

    Raises:
      ValueError: If the prompt does not hold exactly one mask per option.
    """
    text, _ = build_prompt(example, order, tokenizer, fmt)
    ids = tokenizer(text)["input_ids"]
    masks = [i for i, t in enumerate(ids) if t == tokenizer.mask_token_id]
    if len(masks) != len(order):
        raise ValueError(
            f"{example.id}: {len(masks)} masks for {len(order)} options "
            f"(template {fmt.template!r})"
        )
    return MaskEncoding(
        ids, masks, list(order).index(example.gold), list(order), example.image
    )


def encode(
    example: schema.Example,
    tokenizer: Any,
    fmt: config.FormatConfig,
    rng: random.Random | None = None,
) -> MaskEncoding:
    """Encodes a row; with `rng` (training) its options are shuffled."""
    order = list(range(len(example.options)))
    if rng is not None:
        rng.shuffle(order)
    return encode_order(example, order, tokenizer, fmt)


def document_tokens(
    example: schema.Example, tokenizer: Any, fmt: config.FormatConfig
) -> list[tuple[int, CharRange]]:
    """(token index, (part, start, end)) of every prompt token in a part.

    Options in release order. Offsets are character offsets in that part
    (the same offsets as spans), clipped to the part; template, question,
    option and special tokens are left out.
    """
    order = range(len(example.options))
    text, where = build_prompt(example, order, tokenizer, fmt)
    offsets = tokenizer(text, return_offsets_mapping=True)["offset_mapping"]
    out: list[tuple[int, CharRange]] = []
    for t, (a, b) in enumerate(offsets):
        if a == b:
            continue
        for p, (lo, hi) in enumerate(where):
            if a < hi and b > lo:
                out.append((t, (p, max(a, lo) - lo, min(b, hi) - lo)))
                break
    return out


def token_ranges(
    example: schema.Example,
    tokenizer: Any,
    fmt: config.FormatConfig,
    ranges: Sequence[CharRange],
) -> tuple[list[int], list[tuple[int, int]]]:
    """The prompt's token ids, and each character range's [start, end) tokens.

    Options in release order. A token that straddles a boundary belongs to
    both sides; special tokens (offset (0, 0)) belong to none.
    """
    order = range(len(example.options))
    text, where = build_prompt(example, order, tokenizer, fmt)
    enc = tokenizer(text, return_offsets_mapping=True)
    starts = torch.tensor([a for a, _ in enc["offset_mapping"]])
    ends = torch.tensor([b for _, b in enc["offset_mapping"]])
    out: list[tuple[int, int]] = []
    for part, start, end in ranges:
        lo, hi = where[part][0] + start, where[part][0] + end
        first = int(torch.searchsorted(ends, lo, right=True))
        stop = int(torch.searchsorted(starts, hi, right=False))
        out.append((first, stop))
    return enc["input_ids"], out


def _fp32(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """module(x) in fp32, with autocast off; gradients reach the weights."""
    params = {n: p.float() for n, p in module.named_parameters()}
    with torch.autocast(x.device.type, enabled=False):
        return torch.func.functional_call(module, params, (x.float(),))


def mask_logits(model: "PreTrainedModel", hidden: torch.Tensor) -> torch.Tensor:
    """Vocabulary logits [K, V] in fp32 from final hidden states [K, d].

    The head runs in fp32: MLM logits here are ~200 in size, where bf16
    steps by 1-2, which ties options and can change the argmax.
    """
    # HF submodules: torch types Module.__getattr__ as Tensor | Module.
    head, decoder = model.head, model.decoder
    return _fp32(decoder, _fp32(head, hidden))  # ty: ignore[invalid-argument-type]


class Scorer(nn.Module):
    """The encoder and its verbalizer: input ids and mask positions -> s [K].

    The module to train and to hand to Accelerate: scoring inside forward()
    keeps DDP's gradient sync and mixed-precision autocast.
    """

    def __init__(
        self, model: "PreTrainedModel", yes: int, no: int | None
    ) -> None:
        super().__init__()
        self.model = model
        self.yes = yes
        self.no = no
        self.vision: Vision | None = None

    def hidden_states(
        self, input_ids: torch.Tensor, **model_kwargs: Any
    ) -> torch.Tensor:
        """Final hidden states [N, d] of a single (packed) sequence [1, N]."""
        pixels = model_kwargs.pop("pixels", None)
        if pixels is not None:
            if self.vision is None:
                raise ValueError("Image rows require vision.id")
            tokens = self.model.get_input_embeddings()(input_ids)
            patches = self.vision(pixels).to(tokens.dtype)
            model_kwargs["inputs_embeds"] = torch.cat([patches, tokens], dim=1)
            return self.model.model(**model_kwargs).last_hidden_state[0]
        out = self.model.model(input_ids=input_ids, **model_kwargs)
        return out.last_hidden_state[0]

    def scores(self, hidden: torch.Tensor) -> torch.Tensor:
        """S [K] in fp32 from the hidden states at the masks [K, d]."""
        logits = mask_logits(self.model, hidden)
        s = logits[:, self.yes]
        return s if self.no is None else s - logits[:, self.no]

    def forward(
        self,
        input_ids: torch.Tensor,
        masks: torch.Tensor,
        *,
        ground: int | None = None,
        **model_kwargs: Any,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Scores K masks and optionally predicts boxes for one option.

        Pass ground=-1 to explain the prediction or a shuffled gold index
        during training. Without ground this returns only the scores.

        `model_kwargs` reach the attention function (position_ids,
        cu_seqlens, max_seqlen for packed rows, see flash_attention).
        """
        hidden = self.hidden_states(input_ids, **model_kwargs)
        prefix = hidden.size(0) - input_ids.size(1)
        answers = hidden[masks + prefix]
        scores = self.scores(answers)
        if ground is None:
            return scores
        if self.vision is None or not prefix:
            raise ValueError("Grounding requires an image")
        # Only the auxiliary head receives a gold option during training.
        index = scores.argmax() if ground == -1 else ground
        return scores, self.vision.predict(hidden[:prefix], answers[index])


def load_mlm(
    model_id: str,
    revision: str | None = None,
    attention: str = "sdpa",
    dtype: torch.dtype = torch.bfloat16,
) -> "PreTrainedModel":
    """The encoder with its MLM head, on the CPU in eval mode.

    Raises:
      ValueError: If the model is not decoder(head(model(...))).
    """
    import transformers

    model = transformers.AutoModelForMaskedLM.from_pretrained(
        model_id,
        revision=revision,
        dtype=dtype,
        attn_implementation="sdpa" if attention == config.VARLEN else attention,
    )
    if attention == config.VARLEN:
        flash_attention.use(model)
    for name in ("model", "head", "decoder"):
        if not hasattr(model, name):
            raise ValueError(
                f"{type(model).__name__} has no .{name}; expected "
                "decoder(head(model(...)))"
            )
    return model.eval()


def run_config(run: str | pathlib.Path) -> config.EncoderTrainConfig:
    """The resolved config an encoder run was trained with."""
    path = pathlib.Path(run) / "config.yaml"
    return config.load(config.EncoderTrainConfig, path)


class MaskedEncoder(base.DecisionModel):
    """An MLM encoder that answers by one mask per option.

    Attributes:
      fmt: The prompt format.
      loss_kind: The training recipe (losses.option.LOG_WEIGHTS).
      pack_tokens: Tokens per packed forward pass (FA2 varlen only).
      pack_train: Training packs rows too (FA2 varlen only).
    """

    network: Scorer

    def __init__(
        self,
        network: Scorer,
        tokenizer: Any,
        device: str | torch.device,
        fmt: config.FormatConfig,
        loss_kind: config.Loss = "listwise",
        pack_tokens: int = 32768,
        pack_train: bool = True,
    ) -> None:
        super().__init__(network, tokenizer, device)
        self.fmt = fmt
        self.loss_kind = loss_kind
        self.pack_tokens = pack_tokens
        self.pack_train = pack_train
        self.image_root = pathlib.Path(".")

    @classmethod
    def build(
        cls,
        model_cfg: config.EncoderModelConfig,
        fmt: config.FormatConfig,
        device: str | torch.device,
        dtype: torch.dtype = torch.float32,
        loss_kind: config.Loss = "listwise",
        vision_cfg: config.VisionConfig | None = None,
        image_root: str = ".",
        checkpoint: pathlib.Path | None = None,
    ) -> "MaskedEncoder":
        """Loads the encoder named by `model_cfg`.

        Raises:
          ValueError: If the recipe needs a "no" token the format lacks.
        """
        import transformers

        if loss_kind in option.NEEDS_NO_TOKEN and fmt.no_token is None:
            raise ValueError(
                f"loss {loss_kind} needs format.no_token (e.g. ' no'): it is "
                "applied to logit(yes) - logit(no), not to logit(yes) alone"
            )
        if (
            vision_cfg
            and vision_cfg.id
            and model_cfg.attention == config.VARLEN
        ):
            raise ValueError("Use model.attention=sdpa for image rows")
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_cfg.id, revision=model_cfg.revision
        )
        model = load_mlm(
            model_cfg.id, model_cfg.revision, model_cfg.attention, dtype
        )
        scorer = Scorer(model, *verbalizer_ids(tokenizer, fmt))
        if vision_cfg and vision_cfg.id:
            scorer.vision = Vision(
                vision_cfg, model.config.hidden_size, checkpoint
            ).to(dtype)
        scorer.to(device)
        result = cls(
            scorer,
            tokenizer,
            device,
            fmt,
            loss_kind,
            model_cfg.pack_tokens,
            model_cfg.pack_train,
        )
        result.image_root = pathlib.Path(image_root)
        return result

    @classmethod
    def from_run(
        cls,
        run: str | pathlib.Path,
        device: str | torch.device | None = None,
        dtype: torch.dtype = torch.float32,
        attention: str | None = None,
    ) -> "MaskedEncoder":
        """A trained run: <run>/model and the format in <run>/config.yaml.

        fp32 weights (scored under bf16 autocast) by default, as in training:
        bf16 weights also round the residual stream, which over long
        documents flips borderline decisions.
        """
        device = device or base.default_device()
        cfg = run_config(run)
        model_cfg = dataclasses.replace(
            cfg.model,
            id=str(pathlib.Path(run) / "model"),
            revision=None,
            attention=attention or cfg.model.attention,
        )
        encoder = cls.build(
            model_cfg,
            cfg.format,
            device,
            dtype,
            cfg.optim.loss,
            cfg.vision,
            cfg.data.source,
            pathlib.Path(run) / "model" / "vision",
        )
        encoder.eval()
        return encoder

    @property
    def unwrapped(self) -> Scorer:
        """The Scorer without its DDP / compile wrappers."""
        return cast(Scorer, super().unwrapped)

    @property
    def is_packed(self) -> bool:
        """Whether rows are scored in packs (FA2 varlen)."""
        return flash_attention.is_used(self.unwrapped.model)

    def encode(
        self, example: schema.Example, rng: random.Random | None = None
    ) -> MaskEncoding:
        """`encode` with this model's tokenizer and format."""
        if example.image and self.unwrapped.vision is None:
            raise ValueError("Image rows require vision.id")
        return encode(example, self.tokenizer, self.fmt, rng)

    def num_tokens(self, example: schema.Example) -> int:
        """Prompt length including image patches without decoding pixels."""
        length = len(self.encode(example).input_ids)
        tower = self.unwrapped.vision if example.image else None
        return length + (tower.tokens if tower else 0)

    def _pixels(self, ex: MaskEncoding) -> torch.Tensor | None:
        if ex.image is None:
            return None
        tower = self.unwrapped.vision
        if tower is None:
            raise ValueError("Image rows require vision.id")
        return tower.pixels(open_image(self.image_root, ex.image.path))

    @torch.no_grad()
    def score_encoded(
        self, encoded: Sequence[MaskEncoding]
    ) -> list[torch.Tensor]:
        """S [K] per encoded row (in its shown order), packed on FA2 varlen."""
        scorer = self.unwrapped
        lengths = [len(e.input_ids) for e in encoded]
        batches = (
            flash_attention.groups(lengths, self.pack_tokens)
            if self.is_packed
            else [[i] for i in range(len(encoded))]
        )
        out: list[torch.Tensor] = [torch.empty(0)] * len(encoded)
        progress = base.Progress(len(encoded))
        for batch in batches:
            with torch.autocast(self.device.type, dtype=torch.bfloat16):
                packed = flash_attention.pack(
                    [(encoded[i].input_ids, encoded[i].masks) for i in batch],
                    self.device,
                )
                kwargs = packed.model_kwargs() if self.is_packed else {}
                if encoded[batch[0]].image is not None:
                    kwargs["pixels"] = self._pixels(encoded[batch[0]])
                s = scorer(packed.input_ids, packed.masks, **kwargs)
            for i, row in zip(batch, s.split(packed.splits), strict=True):
                out[i] = row.float().cpu()
            progress.update(len(batch))
        return out

    def score(self, examples: Sequence[schema.Example]) -> list[torch.Tensor]:
        """S [K] per example, options in release order."""
        return self.score_encoded([self.encode(e) for e in examples])

    @torch.no_grad()
    def forward_row(
        self, example: schema.Example
    ) -> tuple[MaskEncoding, torch.Tensor, torch.Tensor]:
        """One forward: (encoding, hidden states [N, d] fp32, s [K])."""
        ex = self.encode(example)
        ids = torch.tensor([ex.input_ids], device=self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            hidden = self.unwrapped.hidden_states(ids, pixels=self._pixels(ex))[
                -ids.size(1) :
            ]
            s = self.unwrapped.scores(hidden[ex.masks])
        return ex, hidden.float(), s.float()

    @torch.no_grad()
    def predict_boxes(
        self, example: schema.Example
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns scores and [Q,5] xyxy/confidence for the predicted option."""
        ex = self.encode(example)
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            scores, pred = self.unwrapped(
                torch.tensor([ex.input_ids], device=self.device),
                torch.tensor(ex.masks, device=self.device),
                pixels=self._pixels(ex),
                ground=-1,
            )
        return scores, torch.cat((pred[:, :4], pred[:, 4:].sigmoid()), dim=1)

    def loss(
        self, example: schema.Example, rng: random.Random
    ) -> base.LossOutput:
        """Decision loss on all rows and set loss on annotated images."""
        ex = self.encode(example, rng)
        tower = self.unwrapped.vision
        target = ex.image.boxes if ex.image else None
        weight = tower.cfg.box_weight if tower else 0.0
        supervised = target is not None and weight > 0
        output = self.network(
            torch.tensor([ex.input_ids], device=self.device),
            torch.tensor(ex.masks, device=self.device),
            pixels=self._pixels(ex),
            ground=ex.gold if supervised else None,
        )
        s = output[0] if supervised else output
        decision = option.loss(s, ex.gold, self.loss_kind)
        value = decision
        logs = {"accuracy": (s.argmax() == ex.gold).float()}
        if tower is not None:
            spatial = decision.new_zeros(())
            if supervised:
                gold = torch.as_tensor(
                    target, device=self.device, dtype=torch.float32
                ).reshape(-1, 4)
                spatial = boxes.loss(output[1], gold)
                value = decision + weight * spatial
            logs.update(
                decision_loss=decision.detach(),
                box_loss=spatial.detach(),
                box_supervised=decision.new_tensor(float(supervised)),
            )
        return base.LossOutput(value, {"loss": value.detach(), **logs})

    def training_packs(
        self,
        examples: Sequence[schema.Example],
        rngs: Sequence[random.Random],
    ) -> list[Any]:
        """With pack_train on varlen: encoded rows in packs of pack_tokens."""
        if not (self.pack_train and self.is_packed):
            return super().training_packs(examples, rngs)
        encoded = [
            self.encode(e, rng) for e, rng in zip(examples, rngs, strict=True)
        ]
        groups = flash_attention.groups(
            [len(e.input_ids) for e in encoded], self.pack_tokens
        )
        return [[encoded[i] for i in g] for g in groups]

    def pack_loss(self, pack: Any) -> list[base.LossOutput]:
        """One forward pass over a pack of encoded rows; a loss per row."""
        if not (self.pack_train and self.is_packed):
            return super().pack_loss(pack)
        packed = flash_attention.pack(
            [(e.input_ids, e.masks) for e in pack], self.device
        )
        scores = self.network(
            packed.input_ids, packed.masks, **packed.model_kwargs()
        )
        out = []
        for e, s in zip(pack, scores.split(packed.splits), strict=True):
            value = option.loss(s, e.gold, self.loss_kind)
            hit = (s.argmax() == e.gold).float()
            out.append(
                base.LossOutput(
                    value, {"loss": value.detach(), "accuracy": hit}
                )
            )
        return out

    def save(self, path: pathlib.Path, accelerator: Any) -> None:
        """The encoder weights and tokenizer (fp32, as trained)."""
        if self.device.type == "cpu" and torch.distributed.is_initialized():
            # Accelerate passes GPU IDs even for Gloo on MPS-capable hosts.
            torch.distributed.barrier()
        else:
            accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            accelerator.unwrap_model(self.network).model.save_pretrained(path)
            self.tokenizer.save_pretrained(path)
            if self.unwrapped.vision is not None:
                self.unwrapped.vision.save(path / "vision")
