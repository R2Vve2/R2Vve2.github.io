"""Export the trained tiny-diffusion U-Net to ONNX for the in-browser demo, and check it.

The browser runs the same DDIM + classifier-free guidance loop as tinydiffusion/sampling.py,
so this script also saves the noise schedule (abar) and verifies that ONNX Runtime gives the
same noise prediction as PyTorch."""
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from tinydiffusion.train import load_model

ckpt, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
model, sched = load_model(ckpt, "cpu")
model.eval()

x = torch.randn(2, 1, 28, 28)
t = torch.tensor([999, 999], dtype=torch.long)
y = torch.tensor([3, model.num_classes], dtype=torch.long)
onnx_path = out_dir / "tiny_diffusion_unet.onnx"
torch.onnx.export(model, (x, t, y), onnx_path, input_names=["x", "t", "y"], output_names=["eps"],
                  dynamic_axes={"x": {0: "b"}, "t": {0: "b"}, "y": {0: "b"}, "eps": {0: "b"}},
                  opset_version=17, dynamo=False)
(out_dir / "tiny_diffusion_schedule.json").write_text(json.dumps(
    {"T": sched.T, "num_classes": model.num_classes, "abar": [round(float(a), 8) for a in sched.abar]}))

sess = ort.InferenceSession(str(onnx_path))
for t_val in (999, 500, 10):
    xs = torch.randn(4, 1, 28, 28)
    ts = torch.full((4,), t_val, dtype=torch.long)
    ys = torch.tensor([0, 7, 9, model.num_classes])
    with torch.no_grad():
        ref = model(xs, ts, ys).numpy()
    got = sess.run(None, {"x": xs.numpy(), "t": ts.numpy(), "y": ys.numpy()})[0]
    print(f"t={t_val}: max |torch - onnx| = {np.abs(ref - got).max():.2e}")
print(f"{onnx_path.name}: {onnx_path.stat().st_size / 1e6:.1f} MB")
