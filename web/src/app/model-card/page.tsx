import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import Link from "next/link";
import { words } from "@/lib/vocabulary";

export const metadata = { title: "Model card · Sanket" };
const read = (path: string) => JSON.parse(readFileSync(resolve(process.cwd(), "../reports", path), "utf8"));
const percent = (n: number) => (100 * n).toFixed(1) + "%";

export default function ModelCard() {
  const evaluation: {label:number[]; pred:number[]; n:number; top1:number} = read("runs/transformer_include50/eval_test.json");
  const parity = read("export_include50.json");
  const real = read("real_world.json");
  const confusions = new Map<string, number>();
  evaluation.label.forEach((target, i) => {
    const guess = evaluation.pred[i];
    if (target !== guess) {
      const pair = words[target].display + " → " + words[guess].display;
      confusions.set(pair, (confusions.get(pair) ?? 0) + 1);
    }
  });
  return <main className="page-shell">
    <h1 className="page-title">How recognition works</h1>
    <p className="intro">Sanket classifies one isolated ISL word at a time. It uses hand and upper-body landmarks to follow the sign from movement to prediction.</p>
    <ol aria-label="Recognition pipeline" className="pipeline">
      {["Camera", "Holistic landmarks", "Sign boundaries", "Normalised frames", "Transformer", "Word or “Not sure”"].map(s => <li key={s}>{s}</li>)}
    </ol>
    <section className="card-section"><h2>What the model recognises</h2><div className="metric-grid">
      <div><strong>{percent(evaluation.top1)}</strong><span>Official INCLUDE-50 test top-1</span></div>
      <div><strong>{(parity.size_bytes.int8 / 1e6).toFixed(2)} MB</strong><span>Quantised classifier</span></div>
      <div><strong>{percent(parity.fp32_vs_int8_top1_agreement)}</strong><span>Float and int8 agreement on test</span></div>
    </div><table><caption className="sr-only">Accuracy by evaluation condition</caption><thead><tr><th>Evaluation</th><th>Result</th></tr></thead><tbody>
      <tr><td>Official test clips</td><td>{evaluation.n} clips · {percent(evaluation.top1)} top-1</td></tr>
      <tr><td>Held-out recording sessions</td><td>Unmeasured</td></tr>
      <tr><td>Inferred signer-independent</td><td>Unmeasured</td></tr>
      <tr><td>Real webcams, prompted clips</td><td>{real.status === "measured" ? percent(real.correct / real.signs) : "Awaiting participant recordings"}</td></tr>
    </tbody></table></section>
    <section className="card-section"><h2>Where it makes mistakes</h2>
      <p>On the official test split, the shipped model made these substitutions. The counts show how often each happened.</p>
      <ul className="pairs">{[...confusions].sort((a,b) => b[1]-a[1]).map(([pair,n]) => <li key={pair}>{pair} <strong>×{n}</strong></li>)}</ul>
      <p>INCLUDE was filmed in controlled conditions and has no verified signer identifiers. Everyday lighting, hand occlusion, signing style and imprecise sign boundaries can all change a prediction. Confidence is a model score; the thresholds are provisional.</p>
    </section>
    <section className="card-section"><h2>Privacy and intended use</h2><p>The tracker and classifier run in your browser. Camera frames and keypoints stay on your device. Practice keeps only a streak counter in local storage. The model covers a limited word vocabulary. Interpreting a conversation requires ISL grammar, context and a qualified human interpreter.</p>
      <p>Reference animations use training-split keypoints from INCLUDE by Sridhar, Ganesan, Kumar and Khapra, AI4Bharat / IIT Madras, under CC BY 4.0. Each display uses a cropped, optionally mirrored 2D rendering.</p>
      <div className="flex flex-wrap gap-5"><a href="https://zenodo.org/records/4010759">Dataset and attribution</a><a href="https://github.com/octotat-bot/sanket/blob/main/reports/latest.md">Evaluation report</a><Link href="/benchmark">Benchmark this device</Link></div>
    </section>
  </main>;
}
