"""
bots/heuristic.py — Bot chấm điểm theo mẫu (pattern) đơn giản, KHÔNG học gì cả.

Ý tưởng: với mỗi ô trống, thử đặt quân vào rồi đếm theo 4 hướng xem tạo ra
chuỗi dài bao nhiêu và có bị chặn đầu không. Điểm = điểm tấn công + điểm phòng thủ
(tức là điểm nếu ĐỐI THỦ đặt vào ô đó). Chọn ô điểm cao nhất.

Dùng làm "mốc" để đo model: model AlphaZero tử tế phải thắng bot này gần như tuyệt đối.
"""
from __future__ import annotations
import numpy as np

from game import Board, DIRECTIONS

# (độ dài chuỗi, số đầu mở) -> điểm
SCORES = {
    (5, 0): 1_000_000, (5, 1): 1_000_000, (5, 2): 1_000_000,
    (4, 2): 100_000,   # 4 mở 2 đầu: chắc thắng
    (4, 1): 10_000,    # 4 bị chặn 1 đầu: buộc đối thủ phải chặn
    (3, 2): 5_000,     # 3 mở
    (3, 1): 500,
    (2, 2): 300,
    (2, 1): 50,
    (1, 2): 10,
    (1, 1): 2,
}


def _line_score(stones: np.ndarray, r: int, c: int, p: int) -> int:
    n = stones.shape[0]
    total, threats = 0, 0
    for dr, dc in DIRECTIONS:
        count, open_ends = 1, 0
        for sign in (1, -1):
            rr, cc = r + sign * dr, c + sign * dc
            while 0 <= rr < n and 0 <= cc < n and stones[rr, cc] == p:
                count += 1
                rr, cc = rr + sign * dr, cc + sign * dc
            if 0 <= rr < n and 0 <= cc < n and stones[rr, cc] == 0:
                open_ends += 1
        count = min(count, 5)
        s = SCORES.get((count, open_ends), 0)
        if s >= 5_000:
            threats += 1
        total += s
    if threats >= 2:            # đánh đôi (vd 4-3, 3-3) cực mạnh
        total += 50_000
    return total


class HeuristicBot:
    name = "Heuristic"

    def __init__(self, defense: float = 0.9, noise: float = 0.0, seed=None):
        self.defense = defense
        self.noise = noise      # thêm chút ngẫu nhiên để các ván không giống hệt nhau
        self.rng = np.random.default_rng(seed)

    def reset(self):
        pass

    def get_move(self, board: Board, temp: float = 0.0, return_probs=False):
        n = board.n
        if not board.moves:
            move = (n // 2) * n + n // 2
        else:
            # chỉ xét các ô trống trong bán kính 2 quanh quân đã đánh (giảm tính toán)
            occupied = board.stones != 0
            near = np.zeros_like(occupied)
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    near |= np.roll(np.roll(occupied, dr, 0), dc, 1)
            cand = np.argwhere(near & ~occupied)
            me = board.to_play
            best, best_score = None, -1.0
            for r, c in cand:
                s = _line_score(board.stones, r, c, me) + self.defense * _line_score(board.stones, r, c, -me)
                s += self.noise * self.rng.random() * 10
                if s > best_score:
                    best, best_score = r * n + c, s
            move = int(best)
        if return_probs:
            pi = np.zeros(n * n); pi[move] = 1.0
            return move, pi
        return move
