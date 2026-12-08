"use client";

import { useEffect, useRef, useState } from "react";
import type { Word } from "@/lib/vocabulary";

type Point = [number, number] | null;
interface Motion { frames: Point[][]; t: number[] }

const body = [[1, 2], [1, 3], [3, 5], [2, 4], [4, 6]];
const fingers = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [5, 9, 10, 11, 12], [9, 13, 14, 15, 16], [13, 17, 18, 19, 20], [0, 17]];

function paint(ctx: CanvasRenderingContext2D, frame: Point[], mirror: boolean) {
  const size = ctx.canvas.width;
  ctx.setTransform(size / 512, 0, 0, size / 512, 0, 0);
  ctx.clearRect(0, 0, 512, 512);
  if (mirror) { ctx.translate(512, 0); ctx.scale(-1, 1); }
  function stroke(paths: number[][], offset: number, color: string, width: number) {
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.beginPath();
    for (const path of paths) {
      for (let i = 1; i < path.length; i++) {
        const a = frame[offset + path[i - 1]], b = frame[offset + path[i]];
        if (a && b) { ctx.moveTo(...a); ctx.lineTo(...b); }
      }
    }
    ctx.stroke();
  }
  stroke(body, 0, "#afa8c8", 4);
  stroke(fingers, 7, "#45bfb4", 3);
  stroke(fingers, 28, "#f2a93b", 3);
  frame.forEach((p, i) => {
    if (!p) return;
    ctx.fillStyle = i < 7 ? "#e4dff0" : i < 28 ? "#83d9d2" : "#ffcf78";
    ctx.beginPath();
    ctx.arc(...p, i === 0 ? 6 : i < 7 ? 4 : 2.2, 0, 2 * Math.PI);
    ctx.fill();
  });
}

export default function Skeleton({ word }: { word: Word }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const position = useRef(0);
  const [motion, setMotion] = useState<Motion | null>(null);
  const [failed, setFailed] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [mirror, setMirror] = useState(true);

  useEffect(() => {
    const abort = new AbortController();
    position.current = 0;
    fetch(`/signs/${word.label}.json`, { signal: abort.signal })
      .then(async r => { if (!r.ok) throw Error(); return await r.json() as Motion; })
      .then(m => { if (!abort.signal.aborted) { setMotion(m); setPlaying(!matchMedia("(prefers-reduced-motion: reduce)").matches); } })
      .catch(() => { if (!abort.signal.aborted) setFailed(true); });
    return () => abort.abort();
  }, [word.label]);

  useEffect(() => {
    const ctx = canvas.current?.getContext("2d");
    if (!ctx || !motion) return;
    const { t, frames } = motion;
    const duration = t[t.length - 1] + (t[1] || 40);
    let id = 0, last = performance.now();
    function render(now: number) {
      if (playing) position.current = (position.current + now - last) % duration;
      last = now;
      let i = 0;
      while (i + 1 < t.length && t[i + 1] <= position.current) i++;
      paint(ctx!, frames[i], mirror);
      if (playing) id = requestAnimationFrame(render);
    }
    render(last);
    return () => cancelAnimationFrame(id);
  }, [motion, playing, mirror]);

  return <figure className="skeleton-card">
    <div className="skeleton-stage">
      <canvas ref={canvas} width={640} height={640} role="img" aria-label={`Animated body and hand landmarks for ${word.display}`} />
      {!motion && <p role="status">{failed ? "The reference could not load. Reload to try again." : "Loading reference…"}</p>}
    </div>
    <div className="flex flex-wrap items-center justify-between gap-3 border-t border-line p-3">
      <button className="control" disabled={!motion} onClick={() => setPlaying(!playing)}>{playing ? "Pause" : "Play"} animation</button>
      <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={mirror} onChange={e => setMirror(e.target.checked)} /> Mirror reference</label>
    </div>
    <figcaption className="flex flex-wrap justify-between gap-2 px-3 pb-3 text-xs text-muted">
      <span><span className="text-teal">●</span> Signer’s left hand &nbsp; <span className="text-saffron">●</span> Right hand</span>
      <span>INCLUDE · AI4Bharat · CC BY 4.0</span>
    </figcaption>
  </figure>;
}
