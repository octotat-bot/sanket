"use client";

import { useEffect, useRef, useState } from "react";
import { mulberry32, percentile } from "@/lib/bench/stats";
import { ModelClient } from "@/lib/inference/client";

const WINDOWS = 100;

export default function Benchmark({ labelsHash, specVersion }: { labelsHash: string; specVersion: string }) {
  const active = useRef<ModelClient | null>(null);
  const [device, setDevice] = useState("");
  const [prefer, setPrefer] = useState<"auto" | "wasm">("auto");
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState("");
  const [result, setResult] = useState<{ device: string; backend: string; file: string; median: number; p95: number } | null>(null);

  useEffect(() => {
    function stop() {
      active.current?.dispose();
      active.current = null;
    }
    function onVisibility() {
      if (document.hidden && active.current) {
        stop();
        setBusy(false);
        setStatus("Run interrupted. Keep this tab visible and run again.");
      }
    }
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      document.removeEventListener("visibilitychange", onVisibility);
      stop();
    };
  }, []);

  async function measure() {
    if (active.current || !device.trim()) return;
    setBusy(true);
    setResult(null);
    setStatus("Loading and warming up the sign model…");
    let client: ModelClient | null = null;
    try {
      client = new ModelClient("/models/include50.labels.json", labelsHash, prefer);
      active.current = client;
      const { meta, backend, file } = await client.ready();
      if (active.current !== client) return;
      if (meta.spec_version !== specVersion) throw new Error("The model and keypoint spec versions differ.");
      const [, frames, features] = meta.input.shape;
      const random = mulberry32(0);
      const times: number[] = [];
      setStatus(`Measuring ${WINDOWS} windows…`);
      for (let i = 0; i < WINDOWS; i++) {
        const x = Float32Array.from({ length: frames * features }, () => 2 * random() - 1);
        const { ms } = await client.run(x);
        if (active.current !== client) return;
        times.push(ms);
      }
      setResult({ device: device.trim(), backend, file, median: percentile(times, 50), p95: percentile(times, 95) });
      setStatus(`Measured ${WINDOWS} windows after warm-up.`);
    } catch (error) {
      if (active.current === client) setStatus(error instanceof Error ? error.message : "Measurement failed.");
    } finally {
      if (active.current === client) {
        client?.dispose();
        active.current = null;
        setBusy(false);
      }
    }
  }

  return (
    <>
      <form className="my-6 space-y-5 rounded-xl border border-line bg-surface p-6"
        onSubmit={(event) => { event.preventDefault(); void measure(); }}>
        <label className="block">Device model
          <input className="mt-1 block w-full rounded border border-line bg-ink p-2" required maxLength={100}
            placeholder="e.g. MacBook Pro M3 Pro" value={device} disabled={busy} onChange={(e) => setDevice(e.target.value)} />
        </label>
        <label className="block">Runtime
          <select className="mt-1 block w-full rounded border border-line bg-ink p-2" value={prefer} disabled={busy}
            onChange={(e) => setPrefer(e.target.value === "wasm" ? "wasm" : "auto")}>
            <option value="auto">Automatic (prefer WebGPU)</option>
            <option value="wasm">WebAssembly</option>
          </select>
        </label>
        <button className="rounded bg-paper px-4 py-2 font-bold text-ink disabled:opacity-50"
          disabled={busy || !device.trim()}>Run benchmark</button>
      </form>
      <p role="status" className="text-muted">{status}</p>
      {result && <section aria-label="Benchmark result" className="mt-4">
        <h2 className="font-display text-2xl font-bold">{result.device}</h2>
        <p>{result.backend === "webgpu" ? "WebGPU" : "WebAssembly"} · {result.file}</p>
        <dl className="mt-3 grid grid-cols-2 tabular-nums">
          <dt>Median latency</dt><dd>{result.median.toFixed(2)} ms</dd>
          <dt>95th percentile</dt><dd>{result.p95.toFixed(2)} ms</dd>
        </dl>
      </section>}
    </>
  );
}
