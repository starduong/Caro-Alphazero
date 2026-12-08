"""
model.py — Mạng ResNet 2 đầu (policy + value) giống AlphaGo Zero, viết bằng PyTorch.

            input (2H+1, N, N)
                 │  zero-pad (N -> N+2*pad)
           conv 1x1, C filter
                 │
     ┌── residual block x B ──┐    mỗi block: conv3x3-BN-ReLU-conv3x3-BN (+skip) -ReLU
                 │
        ┌────────┴─────────┐
   POLICY HEAD         VALUE HEAD
   conv1x1(2)-BN-ReLU   conv1x1(1)-BN-ReLU
   FC -> N*N            FC(256)-ReLU -> FC(1) -> tanh
   log_softmax          v ∈ [-1, 1]  (kỳ vọng kết quả với người sắp đi)

Kiến trúc này khớp 1-1 với model public 15x15 (C=64, B=19, pad=2) nên load được trọng số.
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config, GameConfig, ModelConfig, PRETRAINED_PATH

BN_EPS = 1e-5   # epsilon BatchNorm của TensorLayer (mặc định) – giữ nguyên để khớp model gốc


class ResBlock(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(c, eps=BN_EPS)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(c, eps=BN_EPS)

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return F.relu(x + y)


class PolicyValueNet(nn.Module):
    def __init__(self, game: GameConfig, mc: ModelConfig):
        super().__init__()
        self.n = game.board_size
        self.pad = mc.input_pad
        s = self.n + 2 * self.pad               # kích thước không gian bên trong mạng
        c = mc.channels

        self.stem = nn.Conv2d(game.n_planes, c, 1)          # conv 1x1, KHÔNG có BN (giống bản gốc)
        self.tower = nn.Sequential(*[ResBlock(c) for _ in range(mc.blocks)])

        self.p_conv = nn.Conv2d(c, 2, 1)
        self.p_bn = nn.BatchNorm2d(2, eps=BN_EPS)
        self.p_fc = nn.Linear(2 * s * s, self.n * self.n)

        self.v_conv = nn.Conv2d(c, 1, 1)
        self.v_bn = nn.BatchNorm2d(1, eps=BN_EPS)
        self.v_fc1 = nn.Linear(s * s, mc.value_hidden)
        self.v_fc2 = nn.Linear(mc.value_hidden, 1)

    def forward(self, x):
        """x: (B, 2H+1, N, N) -> (log_policy (B, N*N), value (B, 1))"""
        if self.pad:
            x = F.pad(x, (self.pad,) * 4)
        x = self.tower(self.stem(x))

        p = F.relu(self.p_bn(self.p_conv(x))).flatten(1)
        log_p = F.log_softmax(self.p_fc(p), dim=1)

        v = F.relu(self.v_bn(self.v_conv(x))).flatten(1)
        v = torch.tanh(self.v_fc2(F.relu(self.v_fc1(v))))
        return log_p, v


class NetWrapper:
    """Bọc model để MCTS gọi bằng numpy, tự lo device / eval mode / mask nước hợp lệ."""

    def __init__(self, cfg: Config, net: PolicyValueNet | None = None, device: str | None = None):
        self.cfg = cfg
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.net = (net or PolicyValueNet(cfg.game, cfg.model)).to(self.device)

    @torch.no_grad()
    def predict(self, planes: np.ndarray, masks: np.ndarray):
        """planes: (B, C, N, N), masks: (B, N*N) bool -> probs (B, N*N), values (B,)"""
        self.net.eval()
        x = torch.from_numpy(planes).to(self.device)
        log_p, v = self.net(x)
        p = log_p.exp().cpu().numpy()
        p *= masks
        s = p.sum(axis=1, keepdims=True)
        # Nếu mạng dồn hết xác suất vào ô đã có quân (hiếm), chia đều cho các ô hợp lệ
        p = np.where(s > 1e-8, p / np.maximum(s, 1e-8), masks / masks.sum(axis=1, keepdims=True))
        return p, v.squeeze(1).cpu().numpy()

    # ------------------------------------------------------------------ lưu / tải
    def save(self, path: str, **extra):
        torch.save({"config": self.cfg.to_dict(), "state_dict": self.net.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path: str = PRETRAINED_PATH, device: str | None = None) -> "NetWrapper":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg = Config()
        for section, values in ck["config"].items():
            sub = getattr(cfg, section)
            for k, v in values.items():
                setattr(sub, k, v)
        w = cls(cfg, device=device)
        w.net.load_state_dict(ck["state_dict"])
        w.net.eval()
        return w
