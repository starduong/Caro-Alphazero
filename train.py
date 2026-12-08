"""
train.py — Vòng lặp AlphaZero:

    ┌──────────────► SELF-PLAY (model hiện tại + MCTS) ──► mẫu (s, π, z) x8 đối xứng
    │                                                         │
    │                                                   REPLAY BUFFER
    │                                                         │
    └── checkpoint ◄── TRAIN: loss = (z - v)² - πᵀ·log p + c‖θ‖² ◄┘
                          │
                   (định kỳ) ĐÁNH GIÁ với model tốt nhất -> thắng ≥55% thì thay

Cách chạy:
  # 1) Tự train từ đầu trên bàn 9x9 với mạng nhỏ (CPU, thấy tiến bộ sau vài giờ)
  python train.py --small

  # 2) Fine-tune tiếp model public 15x15 (nên có GPU)
  python train.py --init models/caro15_alphazero.pt

  # 3) Train tiếp từ checkpoint
  python train.py --resume checkpoints/latest.pt
"""
from __future__ import annotations
import argparse
import os
import pickle
import random
import time
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

from config import Config, small_config
from evaluate import arena
from game import get_symmetries
from mcts import MCTSPlayer
from model import NetWrapper
from selfplay import generate_games


def train_step(wrapper: NetWrapper, opt, batch):
    states, pis, zs = map(np.stack, zip(*batch))
    dev = wrapper.device
    s = torch.from_numpy(states).to(dev)
    pi = torch.from_numpy(pis).to(dev)
    z = torch.from_numpy(zs).to(dev)

    wrapper.net.train()
    log_p, v = wrapper.net(s)
    value_loss = F.mse_loss(v.squeeze(1), z)                 # (z - v)²
    policy_loss = -(pi * log_p).sum(dim=1).mean()            # cross-entropy -πᵀ log p
    loss = value_loss + policy_loss                          # L2 nằm trong weight_decay của optimizer
    opt.zero_grad()
    loss.backward()
    opt.step()
    with torch.no_grad():
        entropy = -(log_p.exp() * log_p).sum(dim=1).mean()   # theo dõi: policy có đang "tự tin" hơn không
    return loss.item(), value_loss.item(), policy_loss.item(), entropy.item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--small", action="store_true", help="bàn 9x9, mạng nhỏ (train từ đầu trên CPU)")
    ap.add_argument("--init", help="khởi tạo trọng số từ model (vd models/caro15_alphazero.pt)")
    ap.add_argument("--resume", help="train tiếp từ checkpoint (kèm buffer nếu có)")
    ap.add_argument("--iterations", type=int)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--playout", type=int)
    ap.add_argument("--games", type=int, help="số ván self-play mỗi vòng")
    ap.add_argument("--eval-every", type=int)
    ap.add_argument("--eval-games", type=int)
    args = ap.parse_args()

    if args.resume or args.init:
        wrapper = NetWrapper.load(args.resume or args.init)
        cfg = wrapper.cfg
    else:
        cfg = small_config() if args.small else Config()
        wrapper = NetWrapper(cfg)
    if args.iterations: cfg.train.iterations = args.iterations
    if args.workers: cfg.train.workers = args.workers
    if args.playout: cfg.mcts.n_playout = args.playout
    if args.games: cfg.train.games_per_iter = args.games
    if args.eval_every: cfg.train.eval_every = args.eval_every
    if args.eval_games: cfg.train.eval_games = args.eval_games
    tc = cfg.train
    os.makedirs(tc.checkpoint_dir, exist_ok=True)

    opt = torch.optim.Adam(wrapper.net.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    buffer = deque(maxlen=tc.buffer_size)
    start_iter = 0
    buf_path = os.path.join(tc.checkpoint_dir, "buffer.pkl")
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        if "optimizer" in ck:
            opt.load_state_dict(ck["optimizer"])
        start_iter = ck.get("iteration", 0)
        if os.path.exists(buf_path):
            with open(buf_path, "rb") as f:
                buffer.extend(pickle.load(f))

    best_path = os.path.join(tc.checkpoint_dir, "best.pt")
    if not os.path.exists(best_path):
        wrapper.save(best_path, iteration=start_iter)

    n_params = sum(p.numel() for p in wrapper.net.parameters())
    print(f"Bàn {cfg.game.board_size}x{cfg.game.board_size} | {cfg.model.blocks} block x {cfg.model.channels} filter "
          f"({n_params:,} tham số) | {cfg.mcts.n_playout} playout | device={wrapper.device}")

    for it in range(start_iter + 1, tc.iterations + 1):
        t0 = time.time()
        # ---------- 1. SELF-PLAY
        samples, stats = generate_games(wrapper, tc.games_per_iter, tc.workers)
        for s, pi, z in samples:
            for s2, pi2 in get_symmetries(s, pi):          # tăng dữ liệu x8 miễn phí
                buffer.append((s2, pi2.astype(np.float32), z))
        t1 = time.time()

        # ---------- 2. TRAIN
        logs = []
        if len(buffer) >= tc.batch_size:
            n_steps = max(1, tc.epochs_per_iter * len(samples) * 8 // tc.batch_size)
            for _ in range(n_steps):
                logs.append(train_step(wrapper, opt, random.sample(buffer, tc.batch_size)))
        loss, vl, pl, ent = np.mean(logs, axis=0) if logs else (0, 0, 0, 0)
        print(f"[{it:4d}] self-play {stats} ({t1 - t0:.0f}s) | buffer {len(buffer):,} | "
              f"loss {loss:.3f} (v {vl:.3f}, p {pl:.3f}) entropy {ent:.2f} | train {time.time() - t1:.0f}s",
              flush=True)

        # ---------- 3. CHECKPOINT
        latest = os.path.join(tc.checkpoint_dir, "latest.pt")
        wrapper.save(latest, iteration=it, optimizer=opt.state_dict())
        if it % 10 == 0:
            with open(buf_path, "wb") as f:
                pickle.dump(list(buffer), f)

        # ---------- 4. ĐÁNH GIÁ: model mới vs model tốt nhất
        if it % tc.eval_every == 0:
            best = NetWrapper.load(best_path)
            cand = MCTSPlayer(wrapper, cfg.mcts)
            champ = MCTSPlayer(best, cfg.mcts)
            print("  Đánh giá vs best ...")
            w, l, d = arena(cand, champ, tc.eval_games, cfg.game)
            rate = (w + 0.5 * d) / tc.eval_games
            if rate >= tc.eval_win_rate:
                wrapper.save(best_path, iteration=it)
                print(f"  ★ Model mới thắng {rate:.0%} -> cập nhật best.pt")
            else:
                print(f"  Model mới chỉ đạt {rate:.0%} -> giữ best.pt cũ")


if __name__ == "__main__":
    main()
