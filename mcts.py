"""
mcts.py — Monte Carlo Tree Search kiểu AlphaZero (PUCT) + nhiễu Dirichlet + batched inference.

Một lần mô phỏng (playout) gồm 4 bước:
  1. SELECT  : từ gốc, ở mỗi nút chọn a = argmax  Q(s,a) + U(s,a)
               U(s,a) = c_puct * P(s,a) * sqrt(ΣN(s,·)) / (1 + N(s,a))
  2. EXPAND  : tới nút lá chưa mở -> hỏi mạng (P, v) -> tạo các nhánh con với prior P
  3. EVALUATE: v = giá trị mạng dự đoán (thay cho rollout ngẫu nhiên của MCTS cổ điển)
  4. BACKUP  : cộng v ngược lên đường đi, ĐỔI DẤU mỗi tầng (vì 2 người luân phiên)

Batched inference: thay vì gọi mạng cho từng lá (chậm), ta chọn `batch_size` lá cùng lúc.
Để các lần chọn không trùng nhau, dùng "virtual loss": tạm coi nhánh đang chờ là thua,
khiến lần chọn sau ưu tiên nhánh khác. Sau khi có kết quả mạng thì hoàn lại.

Quy ước dấu: tại nút `node`, W[a]/N[a] là giá trị trung bình nhìn từ góc người SẮP ĐI ở `node`.
"""
from __future__ import annotations
import math
import numpy as np

from config import MCTSConfig
from game import Board


class Node:
    __slots__ = ("moves", "P", "N", "W", "children", "expanded", "terminal")

    def __init__(self):
        self.moves = None        # np.array các nước hợp lệ
        self.P = None            # prior từ mạng cho từng nước
        self.N = None            # số lần thăm từng nhánh
        self.W = None            # tổng giá trị từng nhánh
        self.children: dict[int, Node] = {}   # chỉ số nhánh -> nút con
        self.expanded = False
        self.terminal = None     # None, hoặc giá trị cuối ván nhìn từ người sắp đi (-1 thua / 0 hoà)

    def expand(self, moves: np.ndarray, priors: np.ndarray):
        self.moves = moves
        self.P = priors.astype(np.float64)
        self.N = np.zeros(len(moves), dtype=np.float64)
        self.W = np.zeros(len(moves), dtype=np.float64)
        self.expanded = True

    def select(self, c_puct: float) -> int:
        total = self.N.sum()
        # FPU (First Play Urgency): nhánh chưa thăm được gán Q = giá trị trung bình hiện tại của nút,
        # thay vì 0. Nếu để 0, ở thế đang thua (Q các nhánh đã thăm ≈ -0.9) mọi nước vớ vẩn chưa thăm
        # đều trông "tốt hơn" -> MCTS phí lượt mô phỏng vào chúng.
        fpu = self.W.sum() / total if total > 0 else 0.0
        q = np.divide(self.W, self.N, out=np.full_like(self.W, fpu), where=self.N > 0)
        u = c_puct * self.P * math.sqrt(total + 1e-8) / (1.0 + self.N)
        return int(np.argmax(q + u))


class MCTS:
    def __init__(self, net, cfg: MCTSConfig, self_play: bool = False):
        """net: đối tượng có hàm predict(planes, masks) -> (probs, values) (xem model.NetWrapper)."""
        self.net = net
        self.cfg = cfg
        self.self_play = self_play      # True -> thêm nhiễu Dirichlet ở gốc để khám phá
        self.root = Node()

    # ------------------------------------------------------------------ API chính
    def search(self, board: Board, n_playout: int | None = None, early_stop: bool | None = None,
               on_progress=None) -> np.ndarray:
        """
        Chạy MCTS từ `board` cho tới khi gốc có tổng `n_playout` lượt thăm, trả về số lần thăm mọi ô (N*N).
        - Nếu cây được tái sử dụng (update_with_move), các lượt thăm cũ được tính luôn -> đỡ tốn thời gian.
        - early_stop: dừng sớm khi nước nhiều lượt thăm nhất không thể bị vượt nữa
          (khoảng cách với nước thứ 2 > số lượt còn lại). Mặc định bật, trừ khi self-play
          (self-play cần phân phối π đầy đủ để làm nhãn train).
        """
        n_playout = n_playout or self.cfg.n_playout
        if early_stop is None:
            early_stop = self.cfg.early_stop and not self.self_play
        if not self.root.expanded:
            self._evaluate_and_expand([(self.root, board)])
        if self.self_play:
            self._add_dirichlet_noise(self.root)

        done = int(self.root.N.sum())
        while done < n_playout:
            k = min(self.cfg.batch_size, n_playout - done)
            self._run_batch(board, k)
            done += k
            if on_progress:
                on_progress(done / n_playout)
            if early_stop and len(self.root.N) > 1:
                top2 = np.partition(self.root.N, -2)[-2:]
                if top2[1] - top2[0] > n_playout - done:
                    break

        visits = np.zeros(board.n * board.n, dtype=np.float64)
        visits[self.root.moves] = self.root.N
        return visits

    def get_action_probs(self, board: Board, temp: float = 1e-3, n_playout: int | None = None):
        """π(a) ∝ N(a)^(1/τ). τ=1: đi theo tỉ lệ số lần thăm (khám phá); τ->0: chọn nước thăm nhiều nhất."""
        visits = self.search(board, n_playout)
        if temp < 1e-2:
            pi = np.zeros_like(visits)
            best = np.flatnonzero(visits == visits.max())
            pi[best] = 1.0 / len(best)
            return pi
        x = visits ** (1.0 / temp)
        return x / x.sum()

    def root_value(self) -> float:
        """Giá trị gốc ước lượng bởi tìm kiếm (góc người sắp đi), dùng để hiển thị tỉ lệ thắng."""
        n = self.root.N.sum()
        return float(self.root.W.sum() / n) if n > 0 else 0.0

    def update_with_move(self, move: int):
        """Tái sử dụng cây con sau khi đi nước `move` (tiết kiệm mô phỏng)."""
        if self.root.expanded:
            idx = np.flatnonzero(self.root.moves == move)
            if len(idx) and int(idx[0]) in self.root.children:
                self.root = self.root.children[int(idx[0])]
                return
        self.root = Node()

    def reset(self):
        self.root = Node()

    # ------------------------------------------------------------------ bên trong
    def _run_batch(self, root_board: Board, k: int):
        vl = self.cfg.virtual_loss
        pending = []            # (path, leaf, board) cần hỏi mạng
        for _ in range(k):
            node, board, path = self.root, root_board.copy(), []
            # 1. SELECT
            while node.expanded and node.terminal is None:
                a = node.select(self.cfg.c_puct)
                path.append((node, a))
                node.N[a] += vl          # virtual loss
                node.W[a] -= vl
                board.play(int(node.moves[a]))
                if a not in node.children:
                    node.children[a] = Node()
                node = node.children[a]
            if board.game_over and node.terminal is None:
                # người vừa đi đã thắng -> người sắp đi thua (-1); hoà -> 0
                node.terminal = 0.0 if board.winner == 0 else -1.0
            pending.append((path, node, board))

        # 2+3. EXPAND & EVALUATE (gom các lá chưa mở, gọi mạng 1 lần)
        to_eval, seen = [], set()
        for _, node, board in pending:
            if node.terminal is None and not node.expanded and id(node) not in seen:
                seen.add(id(node))
                to_eval.append((node, board))
        values = self._evaluate_and_expand(to_eval) if to_eval else {}

        # 4. BACKUP
        for path, node, _ in pending:
            v = node.terminal if node.terminal is not None else values.get(id(node), 0.0)
            for parent, a in reversed(path):
                v = -v                       # đổi góc nhìn sang người đi ở nút cha
                parent.N[a] += 1 - vl        # hoàn virtual loss + thêm 1 lượt thăm thật
                parent.W[a] += v + vl

    def _evaluate_and_expand(self, items):
        planes = np.stack([b.encode() for _, b in items])
        masks = np.stack([b.legal_mask() for _, b in items])
        probs, values = self.net.predict(planes, masks)
        out = {}
        for (node, board), p, v in zip(items, probs, values):
            moves = board.legal_moves()
            node.expand(moves, p[moves])
            out[id(node)] = float(v)
        return out

    def _add_dirichlet_noise(self, node: Node):
        noise = np.random.dirichlet([self.cfg.dirichlet_alpha] * len(node.moves))
        eps = self.cfg.dirichlet_eps
        node.P = (1 - eps) * node.P + eps * noise


class MCTSPlayer:
    """Người chơi dùng MCTS + mạng. Dùng chung cho self-play, đánh giá và giao diện."""

    name = "AlphaZero"

    def __init__(self, net, cfg: MCTSConfig, self_play=False, n_playout=None):
        self.mcts = MCTS(net, cfg, self_play)
        self.cfg = cfg
        self.n_playout = n_playout or cfg.n_playout

    def reset(self):
        self.mcts.reset()

    def get_move(self, board: Board, temp: float = 1e-3, return_probs=False):
        pi = self.mcts.get_action_probs(board, temp, self.n_playout)
        move = int(np.random.choice(len(pi), p=pi))
        if self.mcts.self_play:
            self.mcts.update_with_move(move)      # self-play: tái sử dụng cây cho cả 2 bên
        else:
            self.mcts.reset()                     # đấu với người/bot khác: dựng cây mới mỗi nước
        return (move, pi) if return_probs else move
