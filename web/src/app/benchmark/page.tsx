import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import Link from "next/link";
import Benchmark from "./benchmark";

export default function BenchmarkPage() {
  const vocab: { words: { id: number; label: string }[] } = JSON.parse(
    readFileSync(resolve(process.cwd(), "../spec/vocab_include50.json"), "utf8"),
  );
  const spec: { spec_version: string } = JSON.parse(readFileSync(resolve(process.cwd(), "../spec/keypoints.json"), "utf8"));
  const labels = [...vocab.words].sort((a, b) => a.id - b.id).map((word) => word.label);
  const hash = createHash("sha256").update(JSON.stringify(labels)).digest("hex");
  return (
    <main className="mx-auto w-full max-w-2xl flex-1 px-5 py-12">
      <Link href="/" className="text-muted underline underline-offset-4">Back to live recognition</Link>
      <h1 className="mt-8 font-display text-4xl font-bold">Model latency</h1>
      <p className="my-4 text-lg text-muted">
        Time the sign classifier on this device using synthetic keypoints. Each measurement covers
        one window in the inference worker. Camera capture and hand tracking are outside this timing.
      </p>
      <Benchmark labelsHash={hash} specVersion={spec.spec_version} />
    </main>
  );
}
