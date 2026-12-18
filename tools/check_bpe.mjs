// node tools/check_bpe.mjs <reference.json>: compare JS token ids with Python's.
import { readFileSync } from "node:fs";
import { BPE } from "../demos/js/bpe.js";

const tok = JSON.parse(readFileSync(new URL("../demos/models/tinygpt_tokenizer.json", import.meta.url), "utf8"));
const bpe = new BPE(tok.merges);
const ref = JSON.parse(readFileSync(process.argv[2], "utf8"));
let bad = 0;
for (const { text, ids } of ref) {
  const got = bpe.encode(text);
  if (got.join() !== ids.join()) { bad++; console.log("DIFF", JSON.stringify(text.slice(0, 60)), got.slice(0, 12), ids.slice(0, 12)); }
  if (bpe.decode(got) !== text) { bad++; console.log("ROUNDTRIP", JSON.stringify(text.slice(0, 60))); }
}
console.log(`${ref.length} texts, ${ref.reduce((n, r) => n + r.ids.length, 0)} tokens, mismatches: ${bad}`);
