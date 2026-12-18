// Compare the browser port with Python scores: node tools/check_shield.mjs <python_scores.json>
import { readFileSync } from "node:fs";
import { PromptShield } from "../demos/js/shield.js";

const shield = new PromptShield(JSON.parse(readFileSync(new URL("../demos/models/prompt_shield.json", import.meta.url), "utf8")));
const ref = JSON.parse(readFileSync(process.argv[2], "utf8"));
let worst = 0, verdictDiff = 0, ruleDiff = 0;
for (const x of ref) {
  const s = shield.scan(x.text);
  const d = Math.abs(s.risk - x.risk);
  if (d > worst) worst = d;
  if (s.flagged !== x.flagged) { verdictDiff++; console.log("VERDICT DIFF", x.risk.toFixed(4), s.risk.toFixed(4), x.text.slice(0, 80)); }
  const ids = s.hits.map((h) => h.id).sort().join(",");
  if (ids !== x.rules.slice().sort().join(",")) { ruleDiff++; console.log("RULE DIFF", ids, "vs", x.rules.join(","), x.text.slice(0, 80)); }
}
console.log(`${ref.length} texts: max |risk js - py| = ${worst.toExponential(2)}, verdict differences ${verdictDiff}, rule-set differences ${ruleDiff}`);
