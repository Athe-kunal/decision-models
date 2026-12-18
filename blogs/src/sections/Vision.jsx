import { useState } from "react";
import { Toggle } from "../components/Controls.jsx";

function Figure({ evidence = false }) {
  return (
    <svg width="106" height="78" viewBox="0 0 106 78" role="img"
      aria-label={evidence ? "Evidence box around the taller right bar" : "Two bars, the right one taller"}>
      <path d="M8 6V70H100" stroke="currentColor" fill="none" />
      <path d="M22 69V42H45V69 M61 69V13H84V69" fill="var(--c1)" />
      {evidence && <rect x="56" y="8" width="33" height="65" stroke="var(--c5)" fill="none" strokeWidth="2" />}
    </svg>
  );
}

function Branch({ decoder, training }) {
  return (
    <div className="vision-lane" style={{ "--lane": decoder ? "var(--c2)" : "var(--c3)" }}>
      <strong>{decoder ? "Qwen3 · proposed" : "UltraBERT · implemented"}</strong>
      <div className="vision-seq">
        <span>576 patches</span> Which bar is taller?
        <code>{decoder ? "[1] Left  [2] Right  Best answer: [" : "[1] <mask> Left  [2] <mask> Right"}</code>
      </div>
      <div className="vision-down" />
      <b>{decoder ? "Causal attention →" : "Bidirectional attention ↔"}</b>
      <small>{decoder ? "Answer tokens see the image and prompt" : "Patches and option masks see each other"}</small>
      <div className="vision-down" />
      <b>{decoder ? "Answer trie · 1] or 2]" : "Yes / no logits at each mask"}</b>
      <small>{training ? (decoder ? "Tree loss + KL anchors" : "Normalized sigmoid loss") : "Highest scoring option · [2] Right"}</small>
      <div className="vision-down" />
      <b>{training ? "Gold" : "Selected"} {decoder ? "suffix state" : "mask state"} + patch states</b>
    </div>
  );
}

export default function Vision() {
  const [mode, setMode] = useState("train");
  const training = mode === "train";
  return (
    <section className="trie-section" id="vision">
      <p className="eyebrow">11 · Visual evidence</p>
      <h2>Which bar is taller?</h2>
      <p className="lede small">
        Follow one illustrated question through two alternative models. Each gets its own trainable
        SigLIP 2 tower and a projection to its language model’s width. Text rows skip the tower.
        The encoder runs today. The Qwen3 vision branch is a design for future training.
      </p>
      <Toggle id="vision-mode" label="Stage" value={mode} onChange={setMode}
        options={[["train", "Training"], ["infer", "Inference"]]} />
      <div className="vision-flow" aria-live="polite">
        <div className="vision-end">
          <Figure />
          <div><b>384 × 384 image → SigLIP 2 Base</b>
            <small>16 × 16 pixel patches → 24 × 24 grid → linear projection + LayerNorm</small></div>
        </div>
        <div className="vision-fork">
          <Branch training={training} />
          <Branch training={training} decoder />
        </div>
        <div className="vision-end">
          <Figure evidence />
          <div><b>16 learned queries attend to patch states</b>
            <small>{training ? "Match labeled regions → objectness + L1 + GIoU" : "Box corners + confidence → highlight the right bar"}</small></div>
        </div>
      </div>
      <p className="lede small">{training
        ? "The answer label selects the state for localization. The image stays unmarked. Missing box labels skip the spatial loss."
        : "The predicted answer selects the state for localization. For Qwen3, this would require reading the winning suffix through its closing bracket."}</p>
    </section>
  );
}
