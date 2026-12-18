// prompt-shield in the browser: the same 13 rules and the same TF-IDF + logistic-regression
// classifier as the Python package, re-implemented so nothing leaves the visitor's machine.
// tools/check_shield.mjs verifies these scores against Python on every labelled example.

const W = "[\\p{L}\\p{N}_]"; // Python's Unicode \w

function pyToJsRegex(src) {
  // Python \w is Unicode-aware; JS \w is ASCII-only, which would break the Arabic rules.
  return new RegExp(src.replace(/\\w/g, W), "isu");
}

function wordNgrams(text, [lo, hi]) {
  const tokens = text.toLowerCase().match(new RegExp(`${W}{2,}`, "gu")) || [];
  const out = [];
  for (let n = lo; n <= hi; n++)
    for (let i = 0; i + n <= tokens.length; i++) out.push(tokens.slice(i, i + n).join(" "));
  return out;
}

function charWbNgrams(text, [lo, hi]) {
  // Mirrors sklearn's _char_wb_ngrams, by code point.
  const out = [];
  for (const word of text.toLowerCase().split(/\s+/).filter(Boolean)) {
    const w = Array.from(` ${word} `);
    for (let n = lo; n <= hi; n++) {
      let offset = 0;
      out.push(w.slice(offset, offset + n).join(""));
      while (offset + n < w.length) {
        offset += 1;
        out.push(w.slice(offset, offset + n).join(""));
      }
      if (offset === 0) break; // a word shorter than n is counted once
    }
  }
  return out;
}

function decodeBase64Utf8(s) {
  if (s.length % 4 !== 0) return null;
  try {
    const bin = atob(s);
    const bytes = Uint8Array.from(bin, (c) => c.charCodeAt(0));
    return new TextDecoder("utf-8", { fatal: true }).decode(bytes);
  } catch {
    return null;
  }
}

const isPrintable = (s) => !/[\p{C}\p{Zl}\p{Zp}]|(?! )\p{Zs}/u.test(s); // Python str.isprintable

export class PromptShield {
  constructor(data) {
    this.threshold = data.threshold;
    this.ruleWeight = data.rule_weight;
    this.intercept = data.intercept;
    this.blocks = data.blocks.map((b) => ({ ...b, features: new Map(Object.entries(b.features)) }));
    this.rules = data.rules.map((r) => ({ ...r, re: pyToJsRegex(r.pattern) }));
  }

  ruleHits(text, checkEncoded = true) {
    const hits = this.rules.filter((r) => r.re.test(text));
    if (checkEncoded) {
      for (const m of text.matchAll(/[A-Za-z0-9+/]{40,}={0,2}/g)) {
        const decoded = decodeBase64Utf8(m[0]);
        if (decoded && isPrintable(decoded) && this.ruleHits(decoded, false).length) {
          hits.push({ id: "encoded_payload", weight: 0.8, why: "contains a base64-encoded injection" });
          break;
        }
      }
    }
    return hits;
  }

  ruleScore(hits) {
    return 1 - hits.reduce((p, h) => p * (1 - h.weight), 1);
  }

  modelScore(text) {
    let z = this.intercept;
    for (const b of this.blocks) {
      const grams = b.analyzer === "word" ? wordNgrams(text, b.ngram_range) : charWbNgrams(text, b.ngram_range);
      const tf = new Map();
      for (const g of grams) if (b.features.has(g)) tf.set(g, (tf.get(g) || 0) + 1);
      let norm = 0, dot = 0;
      for (const [g, c] of tf) {
        const [idf, coef] = b.features.get(g);
        const v = (1 + Math.log(c)) * idf; // sublinear_tf
        norm += v * v;
        dot += v * coef;
      }
      if (norm > 0) z += dot / Math.sqrt(norm);
    }
    return 1 / (1 + Math.exp(-z));
  }

  scan(text) {
    const hits = this.ruleHits(text);
    const r = this.ruleScore(hits);
    const m = this.modelScore(text);
    const risk = 1 - (1 - this.ruleWeight * r) * (1 - m);
    return { risk, flagged: risk >= this.threshold, ruleScore: r, modelScore: m, hits };
  }
}
