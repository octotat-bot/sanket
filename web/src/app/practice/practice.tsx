"use client";
import { useState, useSyncExternalStore } from "react";
import { useSearchParams } from "next/navigation";
import type { Decision } from "@/lib/live/decide";
import type { Word } from "@/lib/vocabulary";
import LiveClient from "../live-client";
import Skeleton from "../skeleton";

const storageKey = "sanket-practice-streak";
function readStreak() {
  try {
    const n = Number(localStorage.getItem(storageKey));
    return Number.isSafeInteger(n) && n > 0 ? n : 0;
  } catch { return 0; }
}
function subscribe(callback: () => void) {
  window.addEventListener("storage", callback);
  return () => window.removeEventListener("storage", callback);
}

export default function Practice({ words }: { words: Word[] }) {
  const initial = useSearchParams().get("word");
  const [label, setLabel] = useState(words.find(w => w.label === initial)?.label ?? "hello");
  const [active, setActive] = useState(false);
  const [attempt, setAttempt] = useState<Decision | null>(null);
  const stored = useSyncExternalStore(subscribe, readStreak, () => 0);
  const [sessionStreak, setSessionStreak] = useState<number | null>(null);
  const streak = sessionStreak ?? stored;
  const target = words.find(w => w.label === label)!;
  const guess = words.find(w => w.label === attempt?.top[0].label);
  function scored(d: Decision) {
    setAttempt(d);
    const next = d.accepted && d.top[0].label === label ? streak + 1 : 0;
    setSessionStreak(next);
    try { localStorage.setItem(storageKey, String(next)); } catch { /* Session still works. */ }
  }
  return <>
    <div className="dictionary-layout">
      <div><label className="field">Target word<select value={label} onChange={e => { setLabel(e.target.value); setActive(false); setAttempt(null); }}>
        {words.map(w => <option key={w.id} value={w.label}>{w.display}</option>)}
      </select></label>
      <p className="my-6 text-muted">Keep your shoulders and both hands in view. Copy the mirrored reference as you would a reflection.</p>
      <button className="action" onClick={() => { setActive(!active); setAttempt(null); }}>{active ? "End practice" : "Try with camera"}</button>
      <p className="mt-6">Current streak <strong className="text-saffron">{streak}</strong></p>
      <div className="mt-4" role="status">{attempt && <><strong>{!attempt.accepted ? "Try again" : guess?.id === target.id ? "Word matched" : `Recognised ${guess?.display}`}</strong>
        <p className="mt-1 text-muted">Top guess: {guess?.display} · {Math.round(attempt.top[0].p * 100)}% model confidence.</p>
        {(!attempt.accepted || guess?.id !== target.id) && <p className="mt-2">Compare the hand shape and the direction of movement with the reference.</p>}</>}</div>
      </div><Skeleton key={target.id} word={target} />
    </div>
    {active && <section className="mt-8"><h2 className="mb-4 font-display text-2xl">Your attempt · {target.display}</h2>
      <LiveClient key={label} words={words} onDecision={scored} /></section>}
  </>;
}
