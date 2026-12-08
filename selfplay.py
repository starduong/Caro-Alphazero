"""
selfplay.py — Sinh dữ liệu train bằng cách cho model tự đánh với chính nó (đa tiến trình).

Mỗi nước đi ta lưu 1 mẫu (s, π, z):
  s : trạng thái bàn cờ đã mã hoá (Board.encode)
  π : phân phối số lần thăm của MCTS ở gốc  -> "nhãn" cho policy head (MCTS mạnh hơn mạng thô)
  z : kết quả cuối ván nhìn từ người đi ở trạng thái đó (+1 thắng, -1 thua, 0 hoà) -> nhãn cho value head

Chạy thử:  python selfplay.py --games 2 --playout 100
"""
from __future__ import annotations
import argparse
import multiprocessing as mp
import time

import numpy as np
import torch

from config import Config, PRETRAINED_PATH
from game import Board
from mcts import MCTSPlayer
from model import NetWrapper, PolicyValueNet


def play_one_game(player: MCTSPlayer, cfg: Config, verbose=False):
    board = Board(cfg.game)
    player.reset()
    states, pis, to_plays = [], [], []
    while not board.game_over:
        # Các nước đầu: τ=1 để đa dạng khai cuộc; sau đó τ≈0 để đi nước tốt nhất
        temp = 1.0 if len(board.moves) < cfg.mcts.temp_moves else 1e-3
        move, pi = player.get_move(board, temp=temp, return_probs=True)
        states.append(board.encode())
        pis.append(pi.astype(np.float32))
        to_plays.append(board.to_play)
        board.play(move)
    if verbose:
        print(board, "\nwinner:", board.winner, "moves:", len(board.moves))
    z = np.array([0.0 if board.winner == 0 else (1.0 if p == board.winner else -1.0)
                  for p in to_plays], dtype=np.float32)
    return list(zip(states, pis, z)), board.winner, len(board.moves)


# ---------------------------------------------------------------------- đa tiến trình
_worker = {}


def _init_worker(cfg_dict, state_dict, seed):
    torch.set_num_threads(1)                    # mỗi tiến trình 1 luồng, tránh tranh CPU
    np.random.seed(seed + mp.current_process()._identity[0] if mp.current_process()._identity else seed)
    cfg = Config()
    for section, values in cfg_dict.items():
        for k, v in values.items():
            setattr(getattr(cfg, section), k, v)
    net = PolicyValueNet(cfg.game, cfg.model)
    net.load_state_dict(state_dict)
    wrapper = NetWrapper(cfg, net, device="cpu")
    _worker["cfg"] = cfg
    _worker["player"] = MCTSPlayer(wrapper, cfg.mcts, self_play=True)


def _worker_game(_):
    return play_one_game(_worker["player"], _worker["cfg"])


def generate_games(wrapper: NetWrapper, n_games: int, workers: int = 1):
    """Trả về (danh sách mẫu, thống kê). workers=1 chạy trực tiếp (dễ debug)."""
    cfg = wrapper.cfg
    if workers <= 1:
        player = MCTSPlayer(wrapper, cfg.mcts, self_play=True)
        results = [play_one_game(player, cfg) for _ in range(n_games)]
    else:
        sd = {k: v.cpu() for k, v in wrapper.net.state_dict().items()}
        ctx = mp.get_context("spawn")           # Windows bắt buộc spawn
        with ctx.Pool(workers, initializer=_init_worker,
                      initargs=(cfg.to_dict(), sd, int(time.time()))) as pool:
            results = pool.map(_worker_game, range(n_games))
    samples = [s for game, _, _ in results for s in game]
    winners = [w for _, w, _ in results]
    lengths = [l for _, _, l in results]
    stats = {"black_win": winners.count(1), "white_win": winners.count(-1),
             "draw": winners.count(0), "avg_len": float(np.mean(lengths))}
    return samples, stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=PRETRAINED_PATH)
    ap.add_argument("--games", type=int, default=1)
    ap.add_argument("--playout", type=int, default=100)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()

    w = NetWrapper.load(args.model, device="cpu")
    w.cfg.mcts.n_playout = args.playout
    t = time.time()
    if args.workers <= 1:
        player = MCTSPlayer(w, w.cfg.mcts, self_play=True)
        for i in range(args.games):
            samples, winner, n = play_one_game(player, w.cfg, verbose=True)
            print(f"Ván {i + 1}: {len(samples)} mẫu")
    else:
        samples, stats = generate_games(w, args.games, args.workers)
        print(f"{len(samples)} mẫu, {stats}")
    print(f"Thời gian: {time.time() - t:.1f}s")
