import { readFileSync } from "node:fs";
import { resolve } from "node:path";

export interface Word {
  id: number;
  label: string;
  display: string;
  category: string;
}

// Read at build time (the page is prerendered): spec/ is the single source of truth.
const vocab = JSON.parse(readFileSync(resolve(process.cwd(), "../spec/vocab_include50.json"), "utf8")) as {
  words: Word[];
};
export const words = vocab.words;
