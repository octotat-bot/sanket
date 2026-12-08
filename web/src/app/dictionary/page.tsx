import { words } from "@/lib/vocabulary";
import Dictionary from "./dictionary";

export const metadata = { title: "Sign dictionary · Sanket" };
export default function Page() {
  return <main className="page-shell"><h1 className="page-title">Sign dictionary</h1>
    <p className="intro">Explore the {words.length} words Sanket recognises. Select a word to watch its movement.</p>
    <Dictionary words={words} />
  </main>;
}
