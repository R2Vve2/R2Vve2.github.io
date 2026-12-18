# AI engineering portfolio site

Static site (no build step) for GitHub Pages: `index.html`, a printable one-page `cv.html`, and three demos
that run trained models in the visitor's browser.

| Demo | Model | Size | Checked against Python |
|---|---|---|---|
| `demos/diffusion.html` | tiny-diffusion U-Net (ONNX) + DDIM with classifier-free guidance in JS | 8.4 MB | noise prediction within 3e-6 |
| `demos/gpt.html` | tinygpt (ONNX) + byte-level BPE tokenizer in JS | 8.8 MB | logits within 1e-5; 17,041 tokens identical |
| `demos/shield.html` | prompt-shield rules + TF-IDF/logistic regression in JS | 0.6 MB | 828 texts: same verdicts and rule hits, risk within 5e-6 |

## Preview locally

```bash
node tools/serve.mjs 8090      # http://localhost:8090
```

## Rebuild the demo models

```bash
cd ../tiny-diffusion && PYTHONPATH=. python ../portfolio/tools/export_diffusion.py checkpoints/mnist_ema.pt ../portfolio/demos/models
cd ../tinygpt        && PYTHONPATH=. python ../portfolio/tools/export_gpt.py runs/shakespeare ../portfolio/demos/models
cd ../prompt-shield  && python ../portfolio/tools/export_shield.py models/shield.joblib ../portfolio/demos/models/prompt_shield.json
node tools/check_shield.mjs <python_scores.json>   # and tools/check_bpe.mjs, see the scripts for the reference format
```

The demos load ONNX Runtime Web 1.20.1 from jsDelivr. GitHub Pages cannot send the headers needed for
multi-threaded WebAssembly, so inference is single-threaded: about 4 s for four 25-step diffusion samples and
about 60 tokens/s for the GPT on a laptop.

## Before publishing

Replace the placeholders in `cv.html` (name, contact, education) and the brand text in `index.html`.
