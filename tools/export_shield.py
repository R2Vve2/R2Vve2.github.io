"""Export prompt-shield (rules + TF-IDF/logistic-regression classifier) to JSON for the browser.

The browser re-implements sklearn's tokenization (word 1-2 grams, char_wb 3-5 grams, sublinear
tf, idf, per-block L2 norm) and the rule engine. tools/check_shield.mjs compares the JS scores
with Python's on every labelled example."""
import json
import sys
from pathlib import Path

from promptshield.detector import Shield
from promptshield.rules import RULES

model_path, out_path = Path(sys.argv[1]), Path(sys.argv[2])
shield = Shield.load(model_path)
pipe = shield.model
union, clf = pipe.named_steps["features"], pipe.named_steps["clf"]
coef = clf.coef_[0]
blocks, offset = [], 0
for name, vec in union.transformer_list:
    vocab = vec.vocabulary_
    size = len(vocab)
    feats = {term: [round(float(vec.idf_[i]), 5), round(float(coef[offset + i]), 5)] for term, i in vocab.items()}
    blocks.append({"name": name, "analyzer": vec.analyzer, "ngram_range": list(vec.ngram_range), "features": feats})
    offset += size
assert offset == len(coef)
rules = [{"id": r.id, "weight": r.weight, "pattern": r.pattern.pattern, "why": r.why} for r in RULES]
out = {"threshold": shield.threshold, "rule_weight": shield.rule_weight, "intercept": float(clf.intercept_[0]),
       "blocks": blocks, "rules": rules}
out_path.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
print(f"{out_path.name}: {out_path.stat().st_size / 1e6:.2f} MB, features {offset}, rules {len(rules)}")
