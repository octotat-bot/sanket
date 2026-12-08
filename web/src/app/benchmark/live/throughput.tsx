"use client";

import { type RefObject, useEffect, useRef, useState } from "react";

export interface PipelineCounts {
  frames: number;
  predictions: number;
}

interface Measurement extends PipelineCounts {
  device: string;
  elapsed_ms: number;
  backend: string;
  tracker: string;
  browser: string;
}

// Sample cumulative counters from the normal Live pipeline. The wall clock includes frame
// delivery, rendering and asynchronous inference while the camera continues tracking.
export default function Throughput({ counts, enabled, backend, tracker }: {
  counts: RefObject<PipelineCounts>;
  enabled: boolean;
  backend: string;
  tracker: string;
}) {
  const [device, setDevice] = useState("");
  const [status, setStatus] = useState("");
  const [result, setResult] = useState<Measurement | null>(null);
  const [measuring, setMeasuring] = useState(false);
  const timer = useRef<number | null>(null);

  useEffect(() => {
    function interrupt() {
      if (timer.current === null) return;
      window.clearTimeout(timer.current);
      timer.current = null;
      setMeasuring(false);
      setStatus("Run interrupted. Start again with the camera on and this tab visible.");
    }
    const onVisibility = () => { if (document.hidden) interrupt(); };
    if (!enabled) interrupt();
    document.addEventListener("visibilitychange", onVisibility);
    return () => document.removeEventListener("visibilitychange", onVisibility);
  }, [enabled]);

  useEffect(() => () => { if (timer.current !== null) window.clearTimeout(timer.current); }, []);

  function measure() {
    if (!enabled || document.hidden || timer.current !== null || !device.trim()) return;
    const start = { ...counts.current };
    const t0 = performance.now();
    setResult(null);
    setMeasuring(true);
    setStatus("Measuring for 30 seconds. Sign a word, lower your hands, and repeat.");
    timer.current = window.setTimeout(() => {
      timer.current = null;
      setMeasuring(false);
      const elapsed_ms = performance.now() - t0;
      const frames = counts.current.frames - start.frames;
      const predictions = counts.current.predictions - start.predictions;
      if (document.hidden || frames <= 0 || predictions <= 0) {
        setStatus("No complete run. Keep the tab visible and finish at least one sign during the measurement.");
        return;
      }
      setResult({ device: device.trim(), frames, predictions, elapsed_ms, tracker, backend, browser: navigator.userAgent });
      setStatus("Measurement complete.");
    }, 30_000);
  }

  return (
    <section aria-label="Live throughput" className="mb-6 space-y-3 rounded-xl border border-line bg-surface p-5">
      <label className="block">Device model
        <input className="mt-1 block rounded border border-line bg-ink p-2" maxLength={100} value={device}
          placeholder="e.g. MacBook Pro M3 Pro" disabled={measuring} onChange={(e) => setDevice(e.target.value)} />
      </label>
      <button className="rounded bg-paper px-4 py-2 font-bold text-ink disabled:opacity-50"
        disabled={!enabled || measuring || !device.trim()} onClick={measure}>Measure live frame rate</button>
      <p role="status" className="text-muted">{status}</p>
      {result && <div aria-label="Live throughput result" role="region">
        <p className="font-bold">{result.device} · {(1000 * result.frames / result.elapsed_ms).toFixed(1)} fps</p>
        <p>{result.frames} processed frames in {(result.elapsed_ms / 1000).toFixed(2)} s · {result.predictions} completed predictions</p>
        <p>{result.tracker} tracker · {result.backend} classifier</p>
        <a className="underline" download="sanket-live-throughput.json"
          href={`data:application/json;charset=utf-8,${encodeURIComponent(JSON.stringify(result, null, 2))}`}>Save measurement</a>
      </div>}
    </section>
  );
}
