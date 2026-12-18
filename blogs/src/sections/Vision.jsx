import { useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { Stepper } from "../components/Controls.jsx";
import { Part, Tex } from "../components/Math.jsx";

// Fixed by configs/train/{ultrabert,qwen3}_siglip2.yaml and the pinned
// google/siglip2-base-patch16-384 config.
const SIZE = 384, PATCH = 16, GRID = SIZE / PATCH, N = GRID * GRID; // 576
const VIS = 768, WIDTH = 1024, Q = 16;

// The worked chart in normalized xyxy: the right bar is taller.
const LEFT = [0.15, 0.55, 0.4, 0.95];
const RIGHT = [0.55, 0.15, 0.8, 0.95];
const GOLD = [0.53, 0.12, 0.82, 0.96];
// Toy query outputs for the matching step (box, objectness logit).
const TOY = [
  { box: [0.5, 0.15, 0.8, 0.93], logit: 2.2 },
  { box: [0.12, 0.5, 0.42, 0.96], logit: 0.4 },
  { box: [0.3, 0.3, 0.6, 0.6], logit: -1.5 },
];

const sigmoid = (x) => 1 / (1 + Math.exp(-x));
const area = (w, h) => Math.max(w, 0) * Math.max(h, 0);
/** losses/boxes.py giou for one pair. */
function giou(p, t) {
  const overlap = area(Math.min(p[2], t[2]) - Math.max(p[0], t[0]), Math.min(p[3], t[3]) - Math.max(p[1], t[1]));
  const union = area(p[2] - p[0], p[3] - p[1]) + area(t[2] - t[0], t[3] - t[1]) - overlap;
  const hull = area(Math.max(p[2], t[2]) - Math.min(p[0], t[0]), Math.max(p[3], t[3]) - Math.min(p[1], t[1]));
  return overlap / union + union / hull - 1;
}
const l1 = (p, t) => p.reduce((a, v, i) => a + Math.abs(v - t[i]), 0);
/** losses/boxes.py loss with one target: argmin matching, then BCE on all queries. */
function boxLoss() {
  const rows = TOY.map((q) => {
    const d = l1(q.box, GOLD), g = giou(q.box, GOLD);
    const cost = 5 * d + 2 * (1 - g);
    return { ...q, d, g, cost, match: cost - sigmoid(q.logit) };
  });
  const best = rows.reduce((b, r, i) => (r.match < rows[b].match ? i : b), 0);
  const bce = rows.reduce((a, r, i) => a + (i === best ? Math.log1p(Math.exp(-r.logit)) : Math.log1p(Math.exp(r.logit))), 0) / rows.length;
  return { rows, best, regression: rows[best].cost, bce, total: rows[best].cost + bce };
}
const LOSS = boxLoss();
const f2 = (x) => x.toFixed(2);
const f3 = (x) => x.toFixed(3);

const STEPS = [
  { title: "One question, one image" },
  { title: "Pixels to 576 patches" },
  { title: "Project to the language width" },
  { title: "UltraBERT: one bidirectional pass" },
  { title: "Qwen3: one shared visual prefix" },
  { title: "Evidence head: 16 queries" },
  { title: "Matching and the box loss" },
  { title: "Training: mix, rates, holdout" },
  { title: "Inference: answer, then evidence" },
];

export default function Vision() {
  const [step, setStep] = useState(0);
  return (
    <section className="trie-section" id="vision">
      <p className="eyebrow">11 · Visual evidence</p>
      <h2>Adding an image to a decision model</h2>
      <p className="lede small">
        One chart question, followed from pixels to a decision and a box. The same SigLIP 2 tower feeds UltraBERT-380M
        and Qwen3-0.6B. Use the arrows to see what each piece is and why we chose it.
      </p>
      <Stepper steps={STEPS} step={step} setStep={setStep} sectionId="vision" />
      <div className="trie-grid">
        <div className="viz-card">
          <AnimatePresence mode="wait">
            <motion.div key={step} initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} transition={{ duration: 0.25 }}>
              <Visual step={step} />
            </motion.div>
          </AnimatePresence>
        </div>
        <div className="panel">
          <AnimatePresence mode="wait">
            <motion.div key={step} initial={{ opacity: 0, x: 16 }} animate={{ opacity: 1, x: 0 }} exit={{ opacity: 0, x: -10 }} transition={{ duration: 0.22 }}>
              <h3 className="panel-title">{STEPS[step].title}</h3>
              <Text step={step} />
            </motion.div>
          </AnimatePresence>
        </div>
      </div>
    </section>
  );
}

function Text({ step }) {
  if (step === 0)
    return (
      <>
        <Part label="What">
          A row is the usual decision (question, options, gold) plus one image reference with optional evidence boxes.
          Text-only rows from the earlier sections share the same schema and skip the tower entirely.
        </Part>
        <Part label="Why">
          One schema lets text and image rows be mixed, sampled and evaluated by the same trainer. The image itself stays
          unmarked: boxes are training targets, never drawn on the input.
        </Part>
        <Part label="In code">
          <code>schema.ImageRef(path, boxes, evidence)</code>. <code>boxes=None</code> means unlabelled, <code>()</code>{" "}
          means "nothing to point at".
        </Part>
      </>
    );
  if (step === 1)
    return (
      <>
        <Part label="What">
          The whole image is resized to {SIZE} × {SIZE} and cut into {PATCH} × {PATCH} patches:
          <Tex block>{`\\left(\\tfrac{${SIZE}}{${PATCH}}\\right)^2=${GRID}^2=${N}\\ \\text{patches}\\ \\to\\ \\mathbb R^{${N}\\times ${VIS}}`}</Tex>
          SigLIP 2 Base (12 layers) encodes them; its pooling head is dropped, so every patch is kept.
        </Part>
        <Part label="Why">
          A fixed full-frame grid keeps normalized box coordinates valid with no cropping or tiling bookkeeping. The cost
          is aspect distortion on very wide or tall images. SigLIP 2 starts pretrained by default; a random tower is the
          ablation.
        </Part>
        <Part label="In code">
          <code>Vision.pixels</code> (bilinear resize, scale to [−1, 1]) and <code>SiglipVisionModel</code> with{" "}
          <code>vision_use_head=False</code>.
        </Part>
      </>
    );
  if (step === 2)
    return (
      <>
        <Part label="What">
          A linear map and LayerNorm bring each patch to the language model's width ({WIDTH} for both backbones):
          <Tex block>{`z_i=\\gamma\\odot\\operatorname{LN}(W v_i+b),\\quad W\\in\\mathbb R^{${WIDTH}\\times ${VIS}},\\ \\gamma_0=0.02`}</Tex>
        </Part>
        <Part label="Why">
          With γ starting at 0.02 the patches enter as small vectors, so the pretrained language model is barely disturbed
          at step 0 and learns to read them gradually. The projected patches are computed once per image and reused.
        </Part>
        <Part label="In code">
          <pre className="encl-code">{`norm = nn.LayerNorm(width)
nn.init.constant_(norm.weight, 0.02)
self.project = nn.Sequential(nn.Linear(${VIS}, width), norm)`}</pre>
        </Part>
      </>
    );
  if (step === 3)
    return (
      <>
        <Part label="What">
          The {N} patches are prepended to the token embeddings. Attention is bidirectional, so every mask sees the image
          and every patch sees the question and options. Scores are read at the masks, shifted by {N}:
          <Tex block>{`s_k=\\ell_{${N}+m_k}(\\text{yes})-\\ell_{${N}+m_k}(\\text{no})`}</Tex>
        </Part>
        <Part label="Why">
          This is the text recipe unchanged (sigmoid-norm loss, one pass for all K options); the image is just more
          context. Rows run one per forward with SDPA, because FA2 packing has no slot for image embeddings.
        </Part>
        <Part label="In code">
          <code>Scorer.hidden_states</code> concatenates <code>[patches, tokens]</code>; <code>build</code> rejects{" "}
          <code>model.attention=varlen</code> when vision is on.
        </Part>
      </>
    );
  if (step === 4)
    return (
      <>
        <Part label="What">
          The patches are a prefix to every branch of the answer trie. The prefix is expanded, not copied, across branches,
          and the attention mask and positions grow by {N}.
          <Tex block>{`\\text{input}=[\\,z_1..z_{${N}}\\,;\\ \\text{prompt}\\,;\\ \\text{“1]” or “2]”}\\,]`}</Tex>
        </Part>
        <Part label="Why">
          Causal attention means only the prompt and answer read the image. The KL anchors' frozen reference pass reuses
          the same projected prefix, so both models see identical patches and the anchor measures only the LM change.
        </Part>
        <Part label="In code">
          <code>decoder._inputs</code> builds <code>inputs_embeds</code>; <code>VisualDecoder</code> runs tower, Qwen3 and
          head in one forward so DDP sees all three.
        </Part>
      </>
    );
  if (step === 5)
    return (
      <>
        <Part label="What">
          {Q} learned queries, each shifted by the answer's hidden state h, cross-attend (4 heads) to the patch states from
          the language model's last layer. Each query outputs a box and an objectness logit:
          <Tex block>{"x_0=\\sigma(r_1),\\quad x_1=x_0+(1-x_0)\\,\\sigma(r_3)"}</Tex>
          and the same for y, so every box is valid by construction.
        </Part>
        <Part label="Why">
          Conditioning on the answer asks “where is the evidence for <i>this</i> option”, not “what is in the image”. Using
          fused states rather than raw SigLIP output means the patches have already read the question.
        </Part>
        <Part label="In code">
          <code>Vision.predict(patches, answer)</code>. The encoder passes the gold mask's state in training; Qwen3 passes the
          state at the gold suffix's closing “]”.
        </Part>
      </>
    );
  if (step === 6)
    return (
      <>
        <Part label="Matching">
          Queries are paired with targets by the Hungarian algorithm on
          <Tex block>{"C_{ij}=5\\,\\lVert b_i-t_j\\rVert_1+2\\,(1-\\mathrm{GIoU}_{ij})-\\sigma(o_i)"}</Tex>
          Here query {LOSS.best + 1} wins with C = {f2(LOSS.rows[LOSS.best].match)}.
        </Part>
        <Part label="Loss">
          <Tex block>{`L_{\\text{box}}=\\underbrace{${f2(LOSS.regression)}}_{\\text{matched }5L_1+2(1-\\mathrm{GIoU})}+\\underbrace{${f3(LOSS.bce)}}_{\\text{BCE, all queries}}=${f2(LOSS.total)}`}</Tex>
          <Tex block>{"L=L_{\\text{decision}}+\\lambda\\,L_{\\text{box}},\\quad\\lambda=1"}</Tex>
        </Part>
        <Part label="Why">
          Matching makes the loss independent of query order, and unmatched queries learn “no object”. Rows with{" "}
          <code>boxes=None</code> skip this term; <code>()</code> trains background only. Toy boxes, real formula from{" "}
          <code>losses/boxes.py</code>.
        </Part>
      </>
    );
  if (step === 7)
    return (
      <>
        <Part label="Data">
          <code>vision_mixed_grounded</code>: 12,000 training rows, half text (the reasoning mix), 35% Visual7W with boxes,
          15% ScienceQA-IMG without. Images are named by a hash of their pixels; eval images never appear in training.
        </Part>
        <Part label="Rates">
          <table className="results small-table">
            <thead><tr><th></th><th>UltraBERT</th><th>Qwen3 (LoRA r16)</th></tr></thead>
            <tbody>
              <tr><th>language model</th><td>1.5e-5</td><td>1e-4</td></tr>
              <tr><th>tower, projection, head</th><td>3e-5</td><td>3e-5</td></tr>
              <tr><th>random-tower ablation</th><td>3e-4</td><td>3e-4</td></tr>
            </tbody>
          </table>
        </Part>
        <Part label="Why">
          The vision parameters get their own optimizer group so a pretrained tower moves gently and a random one fast.
          Text rows leave the tower unused, so DDP runs with <code>find_unused_parameters</code>.
        </Part>
      </>
    );
  return (
    <>
      <Part label="What">
        Scoring needs no labels: the highest-scoring option is chosen first, then its state drives the evidence head. Boxes
        with high objectness are the model's evidence for its own answer.
      </Part>
      <Part label="Per model">
        UltraBERT reads the winning mask from the same pass (<code>ground=-1</code>). Qwen3 prefills the image prompt once
        for all paths, then reruns the winning path through its closing “]” to get that state.
      </Part>
      <Part label="In code">
        <code>predict_boxes(example)</code> returns the scores and [{Q}, 5] regions: corners plus objectness probability.
      </Part>
    </>
  );
}

/* ---------- visuals ---------- */

function Visual({ step }) {
  if (step === 0) return <RowView />;
  if (step === 1) return <Chart grid caption={`${SIZE} × ${SIZE} input, ${GRID} × ${GRID} grid of ${PATCH}-px patches`} />;
  if (step === 2) return <Projection />;
  if (step === 3) return <Sequence decoder={false} />;
  if (step === 4) return <Sequence decoder />;
  if (step === 5) return <Head />;
  if (step === 6) return <Matching />;
  if (step === 7) return <Mix />;
  return <Chart boxes={[{ box: TOY[0].box, cls: "vis-pred" }]} caption="Illustration: predicted [2] Right and its evidence box (toy output, not a trained run)" />;
}

const S = 240;
const px = (v) => 20 + v * (S - 40);
function Rect({ b, className }) {
  return <rect x={px(b[0])} y={px(b[1])} width={px(b[2]) - px(b[0])} height={px(b[3]) - px(b[1])} className={className} />;
}

function Chart({ grid = false, boxes = [], caption }) {
  return (
    <figure className="vis-fig">
      <svg viewBox={`0 0 ${S} ${S}`} role="img" aria-label="Bar chart: the right bar is taller">
        <rect x={px(0)} y={px(0)} width={px(1) - px(0)} height={px(1) - px(0)} className="vis-frame" />
        <Rect b={LEFT} className="vis-bar" />
        <Rect b={RIGHT} className="vis-bar" />
        {grid &&
          Array.from({ length: GRID + 1 }, (_, i) => (
            <g key={i} className="vis-grid">
              <line x1={px(i / GRID)} x2={px(i / GRID)} y1={px(0)} y2={px(1)} />
              <line y1={px(i / GRID)} y2={px(i / GRID)} x1={px(0)} x2={px(1)} />
            </g>
          ))}
        {boxes.map((b, i) => <Rect key={i} b={b.box} className={b.cls} />)}
      </svg>
      {caption && <figcaption className="viz-label">{caption}</figcaption>}
    </figure>
  );
}

function RowView() {
  return (
    <div className="vis-row">
      <Chart boxes={[{ box: GOLD, cls: "vis-gold" }]} caption="image + gold evidence box (a target, not drawn on the input)" />
      <pre className="encl-code">{`question  Which bar is taller?
options   [1] Left   [2] Right
gold      2
image     images/<sha256>.png
boxes     ((${GOLD.join(", ")}),)
evidence  visual_cot`}</pre>
    </div>
  );
}

function Projection() {
  const stages = [
    ["image", `${SIZE} × ${SIZE} × 3`],
    ["SigLIP 2 Base", `${N} × ${VIS} patch states`],
    ["Linear", `${N} × ${WIDTH}`],
    ["LayerNorm, γ = 0.02", `${N} × ${WIDTH}, small at step 0`],
    ["prefix", `${N} extra positions before the text`],
  ];
  return (
    <div className="pipeline">
      {stages.map(([h, b], i) => (
        <motion.div key={h} className="stage" initial={{ opacity: 0, x: -12 }} animate={{ opacity: 1, x: 0 }} transition={{ delay: i * 0.1 }}>
          <b>{h}</b>
          <span>{b}</span>
        </motion.div>
      ))}
    </div>
  );
}

function Sequence({ decoder }) {
  const text = decoder
    ? ["Which", "bar", "is", "taller?", "[1]", "Left", "[2]", "Right", "Best", "answer:", "["]
    : ["Which", "bar", "is", "taller?", "[1]", "<mask>", "Left", "[2]", "<mask>", "Right"];
  return (
    <div className="vis-seq">
      <div className="vis-tokens">
        <span className="vis-patches">{N} patches</span>
        {text.map((t, i) => (
          <span key={i} className={t === "<mask>" ? "vis-tok vis-mask" : "vis-tok"}>{t}</span>
        ))}
      </div>
      <p className="viz-label">{decoder ? "causal: later tokens see the patches, patches do not see the text" : "bidirectional: patches and masks attend to each other"}</p>
      {decoder ? (
        <div className="vis-branches">
          {["1]", "2]"].map((b) => (
            <div key={b} className="vis-branch">
              <span className="vis-patches small">prefix (shared)</span> … Best answer: [<span className="vis-tok vis-mask">{b}</span>
            </div>
          ))}
          <p className="viz-label">each trie branch reuses the same projected patches; the reference pass does too</p>
        </div>
      ) : (
        <p className="viz-label">s₁, s₂ read at positions {N} + m₁, {N} + m₂</p>
      )}
      <AttnMask causal={decoder} />
    </div>
  );
}

/** Which positions (rows) may attend to which (columns). */
function AttnMask({ causal }) {
  const W = 150, P = 60, at = 24;
  const fill = causal ? `M${at} ${at} L${at + W} ${at + W} L${at} ${at + W} Z` : `M${at} ${at} h${W} v${W} h-${W} Z`;
  return (
    <figure className="vis-fig">
      <svg viewBox={`0 0 ${W + at + 8} ${W + at + 8}`} role="img"
        aria-label={causal ? "Causal mask: text attends to patches, patches do not attend to text" : "Full mask: patches and text attend to each other"}>
        <path d={fill} className="vis-attn" />
        <rect x={at} y={at} width={W} height={W} className="vis-frame" />
        <line x1={at + P} x2={at + P} y1={at} y2={at + W} className="vis-split" />
        <line y1={at + P} y2={at + P} x1={at} x2={at + W} className="vis-split" />
        <text x={at + P / 2} y={16} className="vis-axis">patches</text>
        <text x={at + P + (W - P) / 2} y={16} className="vis-axis">text</text>
        <text x={12} y={at + P / 2} className="vis-axis" transform={`rotate(-90 12 ${at + P / 2})`}>patches</text>
        <text x={12} y={at + P + (W - P) / 2} className="vis-axis" transform={`rotate(-90 12 ${at + P + (W - P) / 2})`}>text</text>
      </svg>
      <figcaption className="viz-label">attention mask: rows attend to shaded columns</figcaption>
    </figure>
  );
}

function Head() {
  const stages = [
    ["h (answer state)", "gold mask, or gold “]”, 1 × 1024"],
    [`${Q} queries + h`, `${Q} × ${WIDTH}`],
    ["cross-attention", `keys, values: ${N} fused patch states`],
    ["LayerNorm → Linear(5)", "x₀, y₀, fx, fy, objectness"],
    ["boxes", `${Q} × 4 corners + ${Q} objectness`],
  ];
  return (
    <div className="pipeline">
      {stages.map(([h, b], i) => (
        <motion.div key={h} className="stage" initial={{ opacity: 0, x: -12 }} animate={{ opacity: 1, x: 0 }} transition={{ delay: i * 0.1 }}>
          <b>{h}</b>
          <span>{b}</span>
        </motion.div>
      ))}
    </div>
  );
}

function Matching() {
  return (
    <div className="vis-row">
      <Chart
        boxes={[
          { box: GOLD, cls: "vis-gold" },
          ...LOSS.rows.map((r, i) => ({ box: r.box, cls: i === LOSS.best ? "vis-pred" : "vis-other" })),
        ]}
        caption="gold (dashed) and three toy query boxes; the matched one is solid"
      />
      <table className="results small-table">
        <thead><tr><th>query</th><th>L1</th><th>GIoU</th><th>σ(o)</th><th>C</th></tr></thead>
        <tbody>
          {LOSS.rows.map((r, i) => (
            <tr key={i}>
              <th>{i + 1}</th>
              <td>{f2(r.d)}</td>
              <td>{f2(r.g)}</td>
              <td>{f2(sigmoid(r.logit))}</td>
              <td className={i === LOSS.best ? "best" : ""}>{f2(r.match)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Mix() {
  const parts = [
    ["text (reasoning mix)", 50, "var(--m1)"],
    ["Visual7W, with boxes", 35, "var(--m2)"],
    ["ScienceQA-IMG, no boxes", 15, "var(--m3)"],
  ];
  const starts = parts.map((_, i) => parts.slice(0, i).reduce((a, p) => a + p[1], 0));
  return (
    <figure className="vis-fig">
      <svg viewBox="0 0 400 40" role="img" aria-label="Training mix: 50% text, 35% Visual7W, 15% ScienceQA-IMG">
        {parts.map(([name, w, c], i) => (
          <rect key={name} x={starts[i] * 4 + 1} y={4} width={w * 4 - 2} height={30} rx={4} fill={c} />
        ))}
      </svg>
      <ul className="vis-legend">
        {parts.map(([name, w, c]) => (
          <li key={name}><span style={{ background: c }} />{w}% {name}</li>
        ))}
      </ul>
      <figcaption className="viz-label">12,000 training rows; held-out images are chosen by pixel hash before sampling</figcaption>
    </figure>
  );
}
