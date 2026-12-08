import Link from "next/link";
import { words } from "@/lib/vocabulary";
import LiveClient from "../../live-client";

export default function LiveBenchmarkPage() {
  return (
    <main className="mx-auto w-full max-w-7xl flex-1 px-5 py-10">
      <Link href="/benchmark" className="text-muted underline">Back to classifier benchmark</Link>
      <h1 className="mt-6 font-display text-4xl font-bold">Live recognition benchmark</h1>
      <p className="my-5 max-w-3xl text-lg text-muted">
        Start the camera, then measure while signing supported words for 30 seconds.
        Lower your hands between signs and keep this tab visible.
      </p>
      <LiveClient words={words} benchmark />
    </main>
  );
}
