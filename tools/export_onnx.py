"""
Export model PyTorch -> ONNX để chạy trong trình duyệt (web/engine.js dùng ONNX Runtime Web).

    pip install onnx onnxruntime
    python tools/export_onnx.py                       # models/caro15_alphazero.pt -> web/model.onnx
    python tools/export_onnx.py --model checkpoints/best.pt

Tạo 2 file:
  web/model.onnx     batch động  -> dùng cho WASM (CPU)
  web/model_b8.onnx  batch cố định = 8 -> dùng cho WebGPU. (ORT Web 1.20 tính SAI trên WebGPU khi batch
                     động > 1; export batch cố định thì đúng. Batch nhỏ hơn được đệm cho đủ 8.)
Script tự so sánh đầu ra ONNX với PyTorch để chắc chắn export đúng.
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PRETRAINED_PATH, ROOT   # noqa: E402
from game import Board                     # noqa: E402
from model import NetWrapper               # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=PRETRAINED_PATH)
    ap.add_argument("--out", default=os.path.join(ROOT, "web", "model.onnx"))
    args = ap.parse_args()

    w = NetWrapper.load(args.model, device="cpu")
    w.net.eval()
    cfg = w.cfg.game
    dummy = torch.zeros(1, cfg.n_planes, cfg.board_size, cfg.board_size)
    torch.onnx.export(w.net, dummy, args.out, input_names=["x"], output_names=["log_p", "v"],
                      dynamic_axes={"x": {0: "b"}, "log_p": {0: "b"}, "v": {0: "b"}},
                      opset_version=17, dynamo=False)
    out_b8 = args.out.replace(".onnx", "_b8.onnx")
    torch.onnx.export(w.net, dummy.repeat(8, 1, 1, 1), out_b8, input_names=["x"], output_names=["log_p", "v"],
                      opset_version=17, dynamo=False)

    import onnxruntime as ort
    n = cfg.board_size
    c = n // 2 * n + n // 2
    x = np.stack([Board(cfg).encode(), Board.from_moves([c, c + 1, c - n], cfg).encode()])
    lp, v = ort.InferenceSession(args.out).run(None, {"x": x})
    with torch.no_grad():
        lp2, v2 = w.net(torch.from_numpy(x))
    diff = max(np.abs(lp - lp2.numpy()).max(), np.abs(v - v2.numpy()).max())
    print(f"OK -> {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB), sai khác tối đa so với PyTorch: {diff:.2e}")
    x8 = np.concatenate([x, np.zeros((6, *x.shape[1:]), np.float32)])
    lp8, v8 = ort.InferenceSession(out_b8).run(None, {"x": x8})
    diff8 = max(np.abs(lp8[:2] - lp2.numpy()).max(), np.abs(v8[:2] - v2.numpy()).max())
    print(f"OK -> {out_b8}, sai khác tối đa so với PyTorch: {diff8:.2e}")


if __name__ == "__main__":
    main()
