"""
evaluate.py — Cho các người chơi đấu với nhau, tính tỉ lệ thắng và Elo.

Ví dụ:
  # model public (MCTS 200 playout) vs bot heuristic, 10 ván, đổi màu luân phiên
  python evaluate.py --a models/caro15_alphazero.pt --b heuristic --games 10 --playout 200

  # mạng thô (không MCTS, chỉ lấy argmax policy) vs heuristic
  python evaluate.py --a models/caro15_alphazero.pt --a-raw --b heuristic --games 10

  # checkpoint mới vs model gốc
  python evaluate.py --a checkpoints/latest.pt --b models/caro15_alphazero.pt --games 20
"""
from __future__ import annotations
import argparse
import math
import time

import numpy as np

from bots.heuristic import HeuristicBot
from config import GameConfig, PRETRAINED_PATH
from game import Board
from mcts import MCTSPlayer
from model import NetWrapper


class RawNetPlayer:
    """Chỉ dùng policy head của mạng, không tìm kiếm. Rất nhanh, yếu hơn MCTS."""
    name = "RawNet"

    def __init__(self, net: NetWrapper):
        self.net = net

    def reset(self):
        pass

    def get_move(self, board: Board, temp=1e-3, return_probs=False):
        p, _ = self.net.predict(board.encode()[None], board.legal_mask()[None])
        move = int(np.argmax(p[0]))
        return (move, p[0]) if return_probs else move


def play_game(black, white, game_cfg: GameConfig, verbose=False) -> int:
    """Trả về 1 nếu Đen thắng, -1 nếu Trắng thắng, 0 nếu hoà."""
    board = Board(game_cfg)
    black.reset(); white.reset()
    while not board.game_over:
        player = black if board.to_play == 1 else white
        board.play(player.get_move(board))
    if verbose:
        print(board, "\n")
    return board.winner


def arena(a, b, n_games: int, game_cfg: GameConfig, verbose=False):
    """a và b đổi màu luân phiên. Trả về (thắng, thua, hoà) của a."""
    w = l = d = 0
    for i in range(n_games):
        a_black = (i % 2 == 0)
        res = play_game(a, b, game_cfg, verbose) if a_black else play_game(b, a, game_cfg, verbose)
        res_for_a = res if a_black else -res
        w += res_for_a == 1; l += res_for_a == -1; d += res_for_a == 0
        print(f"  ván {i + 1:3d}: A cầm {'Đen ' if a_black else 'Trắng'} -> "
              f"{'A thắng' if res_for_a == 1 else 'B thắng' if res_for_a == -1 else 'Hoà'}"
              f"   (tổng A {w}-{l}-{d})", flush=True)
    return w, l, d


def elo_diff(score: float) -> float:
    """Chênh lệch Elo ứng với tỉ lệ điểm `score` (thắng=1, hoà=0.5): Δ = -400·log10(1/s - 1)."""
    score = min(max(score, 1e-3), 1 - 1e-3)
    return -400 * math.log10(1 / score - 1)


class EloTable:
    """Bảng Elo nhiều người chơi, cập nhật sau mỗi ván (K-factor cố định)."""

    def __init__(self, k: float = 32, base: float = 1500):
        self.k, self.base, self.r = k, base, {}

    def update(self, a: str, b: str, score_a: float):
        ra, rb = self.r.get(a, self.base), self.r.get(b, self.base)
        ea = 1 / (1 + 10 ** ((rb - ra) / 400))
        self.r[a] = ra + self.k * (score_a - ea)
        self.r[b] = rb - self.k * (score_a - ea)

    def __str__(self):
        return "\n".join(f"{n:30s} {r:7.1f}" for n, r in sorted(self.r.items(), key=lambda x: -x[1]))


def make_player(spec: str, playout: int, raw: bool):
    if spec == "heuristic":
        return HeuristicBot(noise=1.0), None
    w = NetWrapper.load(spec)
    if raw:
        return RawNetPlayer(w), w.cfg.game
    return MCTSPlayer(w, w.cfg.mcts, n_playout=playout), w.cfg.game


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default=PRETRAINED_PATH)
    ap.add_argument("--b", default="heuristic")
    ap.add_argument("--a-raw", action="store_true")
    ap.add_argument("--b-raw", action="store_true")
    ap.add_argument("--games", type=int, default=10)
    ap.add_argument("--playout", type=int, default=200)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    pa, ga = make_player(args.a, args.playout, args.a_raw)
    pb, gb = make_player(args.b, args.playout, args.b_raw)
    game_cfg = ga or gb or GameConfig()
    t = time.time()
    w, l, d = arena(pa, pb, args.games, game_cfg, args.verbose)
    s = (w + 0.5 * d) / args.games
    print(f"\nA: {args.a}{' (raw)' if args.a_raw else ''}\nB: {args.b}{' (raw)' if args.b_raw else ''}")
    print(f"A thắng {w} / thua {l} / hoà {d}  -> điểm {s:.1%}, Elo(A) - Elo(B) ≈ {elo_diff(s):+.0f}")
    print(f"Thời gian {time.time() - t:.0f}s")
