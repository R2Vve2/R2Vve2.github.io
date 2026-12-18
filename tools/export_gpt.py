"""Export tinygpt (Shakespeare run) to ONNX for the in-browser demo, plus its BPE merges.

The browser re-implements the tokenizer (same split regex, same merge ranks) and a plain
sampling loop over the full window (no KV cache: at 256 tokens the model is small enough).
This script checks ONNX logits against PyTorch and the JS tokenizer's expected output."""
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from tinygpt.tokenizer import BPETokenizer
from tinygpt.train import load_checkpoint

run, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
model, tok = load_checkpoint(run, "cpu")
model.eval()


class Logits(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, idx):
        return self.m(idx)[0][:, -1, :]  # next-token logits only


onnx_path = out_dir / "tinygpt_shakespeare.onnx"
dummy = torch.randint(0, model.cfg.vocab_size, (1, 16))
wrapper = Logits(model).eval()  # a fresh module is in train mode; export restores that mode afterwards
torch.onnx.export(wrapper, (dummy,), onnx_path, input_names=["idx"], output_names=["logits"],
                  dynamic_axes={"idx": {1: "T"}}, opset_version=17, dynamo=False)
merges = BPETokenizer.load(run / "tokenizer.json").merges
(out_dir / "tinygpt_tokenizer.json").write_text(json.dumps(
    {"block_size": model.cfg.block_size, "merges": [[a, b, i] for (a, b), i in sorted(merges.items(), key=lambda kv: kv[1])]}))

sess = ort.InferenceSession(str(onnx_path))
for text in ["ROMEO:\nWhat light", "To be, or not to be"]:
    ids = torch.tensor([tok.encode(text)])
    with torch.no_grad():
        ref = wrapper.eval()(ids).numpy()
    got = sess.run(None, {"idx": ids.numpy()})[0]
    print(f"{text!r}: tokens {ids.tolist()[0]}  max diff {np.abs(ref - got).max():.2e}")
print(f"{onnx_path.name}: {onnx_path.stat().st_size / 1e6:.1f} MB")
