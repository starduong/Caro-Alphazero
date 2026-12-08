"""
Chuyển model public 15x15 (TensorFlow/TensorLayer) sang PyTorch.

Nguồn: https://github.com/deep-reinforcement-learning-book/Chapter15-AlphaZero  (thư mục model_15_15_5)
       dựa trên https://github.com/initial-h/AlphaZero_Gomoku_MPI

Chạy:
    python tools/convert_tf_to_torch.py --ckpt _download/ch15/best_policy.model

Những điểm cần chú ý khi chuyển TF -> PyTorch:
  1. Kernel conv: TF lưu [kh, kw, in, out], PyTorch cần [out, in, kh, kw].
  2. Dense: TF lưu W [in, out], PyTorch nn.Linear cần [out, in].
  3. Flatten: TF dùng NHWC nên phẳng hoá theo thứ tự (h, w, c); PyTorch NCHW theo (c, h, w)
     -> phải hoán vị hàng của ma trận dense ngay sau flatten.
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Config, PRETRAINED_PATH            # noqa: E402
from model import NetWrapper                          # noqa: E402
from tools.tf_ckpt_reader import read_checkpoint      # noqa: E402


def conv(tf, name):
    return {"weight": tf[f"model/{name}/kernel"].transpose(3, 2, 0, 1),
            "bias": tf[f"model/{name}/bias"]}


def bn(tf, name):
    return {"weight": tf[f"model/{name}/gamma"], "bias": tf[f"model/{name}/beta"],
            "running_mean": tf[f"model/{name}/moving_mean"],
            "running_var": tf[f"model/{name}/moving_variance"]}


def dense_after_flatten(W, s, ch):
    """W: [s*s*ch (thứ tự h,w,c), out] -> [out, ch*s*s (thứ tự c,h,w)]"""
    out = W.shape[1]
    return W.reshape(s, s, ch, out).transpose(2, 0, 1, 3).reshape(ch * s * s, out).T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="_download/ch15/best_policy.model")
    ap.add_argument("--out", default=PRETRAINED_PATH)
    args = ap.parse_args()

    tf = read_checkpoint(args.ckpt)
    cfg = Config()                      # mặc định đã là kiến trúc 15x15 / 64 filter / 19 block / pad 2
    s = cfg.game.board_size + 2 * cfg.model.input_pad

    sd = {}

    def put(prefix, d):
        for k, v in d.items():
            sd[f"{prefix}.{k}"] = torch.from_numpy(np.ascontiguousarray(v))

    put("stem", conv(tf, "conv2d_1"))
    for i in range(cfg.model.blocks):
        put(f"tower.{i}.conv1", conv(tf, f"resnet_conv2d_{i}_1"))
        put(f"tower.{i}.bn1", bn(tf, f"resnet_bn_{i}_1"))
        put(f"tower.{i}.conv2", conv(tf, f"resnet_conv2d_{i}_2"))
        put(f"tower.{i}.bn2", bn(tf, f"resnet_bn_{i}_2"))
    put("p_conv", conv(tf, "conv2d_2"))
    put("p_bn", bn(tf, "bn_1"))
    put("p_fc", {"weight": dense_after_flatten(tf["model/dense_layer_1/W"], s, 2),
                 "bias": tf["model/dense_layer_1/b"]})
    put("v_conv", conv(tf, "conv2d_3"))
    put("v_bn", bn(tf, "bn_2"))
    put("v_fc1", {"weight": dense_after_flatten(tf["model/dense_layer_2/W"], s, 1),
                  "bias": tf["model/dense_layer_2/b"]})
    put("v_fc2", {"weight": tf["model/flatten_layer_3/W"].T, "bias": tf["model/flatten_layer_3/b"]})

    w = NetWrapper(cfg, device="cpu")
    own = w.net.state_dict()
    for k in own:
        if k.endswith("num_batches_tracked"):
            sd[k] = own[k]
    w.net.load_state_dict(sd, strict=True)   # strict: báo lỗi nếu thiếu / thừa tensor nào
    n_params = sum(p.numel() for p in w.net.parameters())
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    w.save(args.out, source="initial-h/AlphaZero_Gomoku_MPI via Chapter15-AlphaZero model_15_15_5")
    print(f"OK: {n_params:,} tham số -> {args.out}")


if __name__ == "__main__":
    main()
