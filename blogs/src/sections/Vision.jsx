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
          A question with options and a correct answer, as before, plus one image. Some images also come with boxes marking
          where the evidence for the answer is.
        </Part>
        <Part label="Why">
          Text and image questions look the same, so they can be mixed in one training run. The boxes are only used as
          training targets; the model always sees the plain image.
        </Part>
      </>
    );
  if (step === 1)
    return (
      <>
        <Part label="What">
          The whole image is resized to {SIZE} × {SIZE} and cut into {PATCH} × {PATCH}-pixel patches:
          <Tex block>{String.raw`\left(\tfrac{${SIZE}}{${PATCH}}\right)^2=${GRID}^2=${N}\ \text{patches}\ \to\ \mathbb R^{${N}\times ${VIS}}`}</Tex>
          SigLIP 2 turns each patch into a vector, and all {N} are kept rather than pooled into one.
        </Part>
        <Part label="Why">
          Resizing the whole frame keeps box positions meaningful without cropping or tiling. The cost is some stretching
          of very wide or tall images. SigLIP 2 starts from its pretrained weights; a randomly initialised tower is the
          comparison run.
        </Part>
      </>
    );
  if (step === 2)
    return (
      <>
        <Part label="What">
          A linear layer and a normalisation bring each patch to the language model's width ({WIDTH} for both models):
          <Tex block>{String.raw`z_i=\gamma\odot\operatorname{LN}(W v_i+b),\quad W\in\mathbb R^{${WIDTH}\times ${VIS}},\ \gamma_0=0.02`}</Tex>
        </Part>
        <Part label="Why">
          Starting γ at 0.02 makes the patches small at first, so the pretrained language model is barely disturbed and
          learns to use them gradually.
        </Part>
      </>
    );
  if (step === 3)
    return (
      <>
        <Part label="What">
          The {N} patches are placed before the text. Attention goes both ways: every option's mask sees the image, and
          every patch sees the question and options. Scores are read at the masks as before:
          <Tex block>{String.raw`s_k=\ell_{m_k}(\text{yes})-\ell_{m_k}(\text{no})`}</Tex>
        </Part>
        <Part label="Why">
          It is the same text recipe, with the image as extra context, and all options are still scored in one pass.
        </Part>
      </>
    );
  if (step === 4)
    return (
      <>
        <Part label="What">
          The patches are a shared prefix in front of every candidate answer:
          <Tex block>{String.raw`\text{input}=[\,z_1..z_{${N}}\,;\ \text{prompt}\,;\ \text{“1]” or “2]”}\,]`}</Tex>
          The patches attend to each other in both directions, like the image they come from. The text stays causal: it
          reads the image and earlier text, and the image never reads the text.
        </Part>
        <Part label="Why">
          An image has no left-to-right order, so every patch should see the whole image. Keeping the text causal keeps
          Qwen3's usual next-token setup. The image is encoded once and reused for every answer, and the frozen reference model used for the KL anchors sees
          the same patches, so the anchors measure only how the language model changed.
        </Part>
      </>
    );
  if (step === 5)
    return (
      <>
        <Part label="What">
          {Q} learned queries, each combined with the chosen answer's hidden state h, look over the patches after the
          language model has read them. Each query outputs a box and a confidence:
          <Tex block>{"x_0=\\sigma(r_1),\\quad x_1=x_0+(1-x_0)\\,\\sigma(r_3)"}</Tex>
          and likewise for y, so every box is valid.
        </Part>
        <Part label="Why">
          Tying the queries to the answer asks “where is the evidence for this answer”, not “what is in the image”. The
          patches have already seen the question, so they know what to look for.
        </Part>
      </>
    );
  if (step === 6)
    return (
      <>
        <Part label="Matching">
          Each target box is paired with the query that fits it best:
          <Tex block>{"C_{ij}=5\\,\\lVert b_i-t_j\\rVert_1+2\\,(1-\\mathrm{GIoU}_{ij})-\\sigma(o_i)"}</Tex>
          Here query {LOSS.best + 1} wins with C = {f2(LOSS.rows[LOSS.best].match)}.
        </Part>
        <Part label="Loss">
          <Tex block>{String.raw`L_{\text{box}}=\underbrace{${f2(LOSS.regression)}}_{\text{matched }5L_1+2(1-\mathrm{GIoU})}+\underbrace{${f3(LOSS.bce)}}_{\text{confidence, all queries}}=${f2(LOSS.total)}`}</Tex>
          <Tex block>{"L=L_{\\text{decision}}+\\lambda\\,L_{\\text{box}},\\quad\\lambda=1"}</Tex>
        </Part>
        <Part label="Why">
          Pairing makes the loss independent of query order, and the unpaired queries learn to say “nothing here”. Images
          without boxes simply skip this loss. The boxes here are made up; the formula is the one we train with.
        </Part>
      </>
    );
  return (
      <>
        <Part label="Data">
          12,000 training questions: half text, 35% Visual7W with boxes, 15% ScienceQA without. An image used for
          evaluation never appears in training.
        </Part>
        <Part label="Learning rates">
          <table className="results small-table">
            <thead><tr><th></th><th>UltraBERT</th><th>Qwen3 (LoRA)</th></tr></thead>
            <tbody>
              <tr><th>language model</th><td>1.5e-5</td><td>1e-4</td></tr>
              <tr><th>vision parts</th><td>3e-5</td><td>3e-5</td></tr>
              <tr><th>vision, random start</th><td>3e-4</td><td>3e-4</td></tr>
            </tbody>
          </table>
        </Part>
        <Part label="Why">
          The vision parts get their own learning rate: a pretrained tower should move gently, a random one quickly.
          Keeping half the data as text guards the text accuracy we already have.
        </Part>
      </>
    );
  return (
    <>
      <Part label="What">
        No labels are needed. The model picks the highest-scoring answer first, then uses that answer's state to find
        boxes. Confident boxes are its evidence for its own answer.
      </Part>
      <Part label="Why">
        The box explains the decision the model actually made, not the correct answer, so a wrong answer with a wrong box
        is visible as such.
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
      <Chart boxes={[{ box: GOLD, cls: "vis-gold" }]} caption="the image, with the evidence box used as a training target" />
      <div className="vis-card-text">
        <b>Which bar is taller?</b>
        <span>[1] Left · [2] Right · correct: [2]</span>
      </div>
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
      <p className="viz-label">{decoder ? "patches see each other; text looks only backwards" : "bidirectional: patches and masks attend to each other"}</p>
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
        aria-label={causal ? "Prefix mask: patches attend to each other, text attends causally" : "Full mask: patches and text attend to each other"}>
        <path d={fill} className="vis-attn" />
        {causal && <path d={`M${at} ${at} L${at + P} ${at} L${at + P} ${at + P} Z`} className="vis-attn" />}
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
