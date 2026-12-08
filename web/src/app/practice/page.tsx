import { Suspense } from "react";
import { words } from "@/lib/vocabulary";
import Practice from "./practice";

export const metadata = { title: "Practice · Sanket" };
export default function Page() {
  return <main className="page-shell"><h1 className="page-title">Practice</h1>
    <p className="intro">Watch a reference, try the word, then lower your hands to see how the model scored your attempt.</p>
    <Suspense fallback={<p>Loading words…</p>}><Practice words={words} /></Suspense>
  </main>;
}
