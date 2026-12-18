import PromptAndData from "./sections/PromptAndData.jsx";
import TrieLoss from "./sections/TrieLoss.jsx";
import Anchors from "./sections/Anchors.jsx";
// The line-by-line trace of losses.trie.compute is commented out.
// import LossCode from "./sections/LossCode.jsx";
import Results from "./sections/Results.jsx";
import Ablation from "./sections/Ablation.jsx";
import ContextCite from "./sections/ContextCite.jsx";
// import AT2 from "./sections/AT2.jsx";
// Try it is commented out: the model server is now `decision-models-serve` (docs/inference.md).
// import TryIt from "./sections/TryIt.jsx";
import SpanPipeline from "./sections/SpanPipeline.jsx";
import EncoderLoss from "./sections/EncoderLoss.jsx";
import Encoder from "./sections/Encoder.jsx";
import EncoderSize from "./sections/EncoderSize.jsx";
import Vision from "./sections/Vision.jsx";

// Sections in reading order; later ones are added as the walkthrough grows.
const SECTIONS = [
  { n: 1, title: "Prompt and data", id: "top", ready: true },
  { n: 2, title: "Trie and tree loss", id: "trie", ready: true },
  { n: 3, title: "KL anchors", id: "anchors", ready: true },
  // { n: 4, title: "Loss in code", id: "losscode", ready: true },
  { n: 4, title: "Results", id: "results", ready: true },
  { n: 5, title: "Loss ablation", id: "ablation", ready: true },
  { n: 6, title: "ContextCite", id: "contextcite", ready: true },
  // { n: 8, title: "AT2", id: "at2", ready: true },
  { n: 7, title: "Span data", id: "spans", ready: true },
  { n: 8, title: "Encoder loss", id: "encoder-loss", ready: true },
  { n: 9, title: "Encoder", id: "encoder", ready: true },
  { n: 10, title: "Encoder size", id: "encoder-size", ready: true },
  { n: 11, title: "Visual evidence", id: "vision", ready: true },
  // { n: 10, title: "Try it", id: "try", ready: !import.meta.env.PROD },
];

export default function App() {
  return (
    <div className="page" id="top">
      <header className="masthead">
        <span className="brand">Inside LLM-as-Jev</span>
        <nav className="sections" aria-label="Sections">
          {SECTIONS.map((s) => (
            s.ready ? (
              <a key={s.n} className="sec on" href={`#${s.id}`}>
                <b>{s.n}</b> {s.title}
              </a>
            ) : (
              <span key={s.n} className="sec">
                <b>{s.n}</b> {s.title}
              </span>
            )
          ))}
        </nav>
      </header>
      <PromptAndData />
      <TrieLoss />
      <Anchors />
      {/* <LossCode /> */}
      <Results />
      <Ablation />
      <ContextCite />
      {/* <AT2 /> */}
      <SpanPipeline />
      <EncoderLoss />
      <Encoder />
      <EncoderSize />
      <Vision />
      {/* {!import.meta.env.PROD && <TryIt />} */}
    </div>
  );
}
