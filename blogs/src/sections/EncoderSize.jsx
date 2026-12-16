import { useState } from "react";
import { motion } from "framer-motion";
import { useTip } from "./Results.jsx";
import { Toggle } from "../components/Controls.jsx";
import d from "../../data/encoder_size.json";

const pct = (v, k = 1) => (v == null ? "–" : (v * 100).toFixed(k));
const signed = (v) => `${v >= 0 ? "+" : "−"}${Math.abs(v * 100).toFixed(1)}`;
const SIZES = [
  ["small", "UltraBERT-150M", "var(--e2)"],
  ["big", "UltraBERT-380M", "var(--e1)"],
];
const FAMILY = { dec: "var(--m1)", big: "var(--e1)", small: "var(--e2)" };
const J = d.jevbench;
const N_JEV = Object.values(J.counts).reduce((a, b) => a + b, 0);

function Delta({ v }) {
  const tone = Math.min(Math.abs(v) / 0.15, 1) * 55;
  const bg = `color-mix(in srgb, var(${v > 0 ? "--c6" : "--c5"}) ${tone}%, transparent)`;
  return <td className="rs-delta" style={{ background: bg }}>{signed(v)}</td>;
}

/** Test, dev, external and JevBench accuracy of one recipe at both sizes. */
function Cards({ r }) {
  return (
    <div className="rs-cards">
      {SIZES.map(([k, name, color], i) => (
        <motion.div key={k} className="rs-card" style={{ "--mc": color }}
          initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: i * 0.06 }}>
          <h3>{name} · {r.label}</h3>
          <p className="rs-big">{pct(r[k].test)}<small>test accuracy, %</small></p>
          <dl>
            <dt>dev</dt><dd>{pct(r[k].dev)}%</dd>
            <dt>external benchmarks</dt><dd>{pct(r[k].ext)}%</dd>
            <dt>JevBench</dt><dd>{pct(r[k].jev)}%</dd>
          </dl>
        </motion.div>
      ))}
    </div>
  );
}

function PerDataset({ r }) {
  return (
    <div className="results-wrap">
      <table className="rs-table">
        <thead>
          <tr><th>Dataset</th><th className="rs-sub">150M</th><th className="rs-sub">380M</th><th className="rs-sub">150M − 380M</th></tr>
        </thead>
        <tbody>
          {d.datasets.map(([k, name]) => (
            <tr key={k}>
              <th>{name}</th><td>{pct(r.small.per_dataset[k])}</td><td className="rs-b">{pct(r.big.per_dataset[k])}</td>
              <Delta v={r.small.per_dataset[k] - r.big.per_dataset[k]} />
            </tr>
          ))}
          <tr className="rs-total">
            <th>ALL</th><td>{pct(r.small.test)}</td><td className="rs-b">{pct(r.big.test)}</td><Delta v={r.small.test - r.big.test} />
          </tr>
        </tbody>
      </table>
    </div>
  );
}

/** Dev accuracy of every 150M run in the learning-rate sweep; the chosen column is highlighted. */
function Sweep() {
  const mean = (lr) => d.recipes.reduce((s, r) => s + r.sweep[lr], 0) / d.recipes.length;
  return (
    <div className="results-wrap">
      <table className="rs-table">
        <thead>
          <tr><th>Dev accuracy, %</th>{d.lrs.map((lr) => <th key={lr} className={`rs-sub${lr === d.lr ? " on" : ""}`}>lr {lr}</th>)}</tr>
        </thead>
        <tbody>
          {d.recipes.map((r) => (
            <tr key={r.key}>
              <th>{r.label}</th>
              {d.lrs.map((lr) => <td key={lr} className={lr === d.lr ? "rs-sel" : "rs-b"}>{pct(r.sweep[lr])}</td>)}
            </tr>
          ))}
          <tr className="rs-total">
            <th>Mean</th>
            {d.lrs.map((lr) => <td key={lr} className={lr === d.lr ? "rs-sel" : "rs-b"}>{pct(mean(lr))}</td>)}
          </tr>
        </tbody>
      </table>
    </div>
  );
}

/** JevBench accuracy as horizontal bars, sorted, with a hover tooltip per bar. */
function JevBars({ tier }) {
  const { box, show, hide, view } = useTip();
  const rows = [...J.models].sort((a, b) => b[tier] - a[tier]);
  const W = 1000, L = 200, R = 60, row = 30, top = 8;
  const H = top + rows.length * row + 26;
  const x = (v) => L + v * (W - L - R);
  const n = tier === "all" ? N_JEV : J.counts[tier];
  return (
    <figure className="rs-chart" ref={box} onPointerLeave={hide}>
      <figcaption>JevBench accuracy, {tier === "all" ? "all public items" : `${tier} tier`} (n = {n})</figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`JevBench accuracy, ${tier}`}>
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={top} y2={H - 22} className="rs-grid" />
            <text x={x(t)} y={H - 6} textAnchor="middle" className="rs-tick">{t * 100}</text>
          </g>
        ))}
        {rows.map((m, i) => {
          const y = top + i * row;
          return (
            <g key={m.id} onPointerMove={(e) => show(e, <><b>{m.label}</b><span>{pct(m[tier])}% of {n} items</span></>)}>
              <rect x={0} y={y} width={W} height={row} className="rs-hit" />
              <text x={L - 10} y={y + row / 2 + 4} textAnchor="end" className="rs-lab">{m.label}</text>
              <rect x={x(0)} y={y + 4} width={Math.max(x(m[tier]) - x(0), 0)} height={row - 8} rx={4} fill={FAMILY[m.family]} />
              <text x={x(m[tier]) + 6} y={y + row / 2 + 4} className="rs-tick">{pct(m[tier])}</text>
            </g>
          );
        })}
      </svg>
      <p className="rs-note">
        <span style={{ color: "var(--m1)" }}>■</span> decoder · <span style={{ color: "var(--e1)" }}>■</span> UltraBERT-380M ·{" "}
        <span style={{ color: "var(--e2)" }}>■</span> UltraBERT-150M
      </p>
      {view}
    </figure>
  );
}

export default function EncoderSize() {
  const [sel, setSel] = useState("ub_yesno");
  const [tier, setTier] = useState("all");
  const r = d.recipes.find((x) => x.key === sel);
  const se = Math.sqrt(0.6 * 0.4 / N_JEV);
  return (
    <section className="trie-section" id="encoder-size">
      <p className="eyebrow">10 · Encoder size and JevBench</p>
      <h2>A 150M encoder, and an outside benchmark</h2>
      <p className="lede small">
        UltraBERT-150M is trained with the same four recipes, data and schedule as the 380M model. Its learning rate,
        chosen on dev by the mean over recipes, is again {d.lr}. It is 8 to 10 points lower on both the test set and
        the external benchmarks, and below fully fine-tuned Qwen3-0.6B ({pct(d.decoder.test)}% test), so the
        encoder's lead needs the larger model. The recipes do not separate at 150M.
      </p>

      <div className="rs-ctl">
        <Toggle id="size-recipe" label="Recipe" value={sel} onChange={setSel}
          options={d.recipes.map((x) => [x.key, x.label])} />
      </div>
      <Cards r={r} />
      <p className="rs-note">Released at <a href={r.hf}>{r.hf.replace("https://huggingface.co/", "")}</a>.</p>

      <h3 className="sub-h">Test accuracy per dataset</h3>
      <PerDataset r={r} />

      <h3 className="sub-h">Learning rate, chosen on dev</h3>
      <Sweep />
      <p className="rs-note">The same grid as for UltraBERT-380M; one shared rate for all four recipes.</p>

      <h3 className="sub-h">JevBench</h3>
      <p className="lede small">
        The {N_JEV} public items of JevBench v1.4.2.2: short decisions over a state, a question and a label set, in
        three tiers. One standard error is about {(se * 100).toFixed(1)} points, so only Qwen3-4B stands apart; both
        encoder sizes score 58 to 62%, although they are 9 points apart on our test set.
      </p>
      <div className="rs-ctl">
        <Toggle id="jev-tier" label="Items" value={tier} onChange={setTier}
          options={[["all", "All"], ["easy", "Easy"], ["original", "Original"], ["hard", "Hard"]]} />
      </div>
      <JevBars tier={tier} />
    </section>
  );
}
