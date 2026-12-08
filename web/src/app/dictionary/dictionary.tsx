"use client";
import { useState } from "react";
import Link from "next/link";
import type { Word } from "@/lib/vocabulary";
import Skeleton from "../skeleton";

export default function Dictionary({ words }: { words: Word[] }) {
  const [query, setQuery] = useState("");
  const [category, setCategory] = useState("");
  const [label, setLabel] = useState("hello");
  const visible = words.filter(w => (!category || w.category === category) && w.display.toLowerCase().includes(query.trim().toLowerCase()));
  const current = visible.find(w => w.label === label) ?? visible[0];
  return <div className="dictionary-layout">
    <section aria-label="Find a sign">
      <label className="field">Search words<input type="search" placeholder="Search by word" value={query} onChange={e => setQuery(e.target.value)} /></label>
      <label className="field">Category<select value={category} onChange={e => setCategory(e.target.value)}>
        <option value="">All categories</option>{[...new Set(words.map(w => w.category))].sort().map(c => <option key={c}>{c}</option>)}
      </select></label>
      <p className="my-3 text-sm text-muted" role="status">{visible.length} {visible.length === 1 ? "word" : "words"}</p>
      <div className="word-list">{visible.map(w => <button key={w.id} aria-pressed={current?.id === w.id} onClick={() => setLabel(w.label)}>
        <span>{w.display}</span><span className="text-xs text-muted">{w.category}</span></button>)}</div>
    </section>
    {current ? <section aria-label="Selected sign">
      <div className="mb-4 flex flex-wrap items-end justify-between gap-3"><div><p className="text-sm text-muted">{current.category}</p>
        <h2 className="font-display text-4xl font-bold">{current.display}</h2></div>
        <Link className="action" href={`/practice?word=${current.label}`}>Practise this word</Link></div>
      <Skeleton key={current.id} word={current} />
    </section> : <p className="rounded-xl border border-line p-6">No matching signs. Try a different word or category.</p>}
  </div>;
}
