"""
game.py — Luật caro (gomoku), sinh nước đi, kiểm tra thắng, mã hoá trạng thái cho mạng, đối xứng.

Quy ước:
  - Bàn N x N, ô (r, c) <-> nước đi `move = r * N + c`.
  - Quân: 1 = Đen (X, đi trước), -1 = Trắng (O), 0 = trống.
  - `to_play` = người sắp đi (1 hoặc -1).
"""
from __future__ import annotations
import numpy as np

from config import GameConfig

DIRECTIONS = [(0, 1), (1, 0), (1, 1), (1, -1)]   # ngang, dọc, chéo chính, chéo phụ


class Board:
    def __init__(self, cfg: GameConfig | None = None):
        self.cfg = cfg or GameConfig()
        self.n = self.cfg.board_size
        self.stones = np.zeros((self.n, self.n), dtype=np.int8)
        self.moves: list[int] = []      # lịch sử nước đi (dùng cho history planes + undo)
        self.to_play = 1
        self.winner: int | None = None  # None: chưa xong; 1/-1: bên thắng; 0: hoà
        self.win_line: list[int] = []   # các ô tạo thành hàng thắng (cho giao diện)

    # ------------------------------------------------------------------ cơ bản
    def copy(self) -> "Board":
        b = Board.__new__(Board)
        b.cfg, b.n = self.cfg, self.n
        b.stones = self.stones.copy()
        b.moves = self.moves.copy()
        b.to_play, b.winner, b.win_line = self.to_play, self.winner, self.win_line.copy()
        return b

    @property
    def game_over(self) -> bool:
        return self.winner is not None

    def legal_moves(self) -> np.ndarray:
        return np.flatnonzero(self.stones.ravel() == 0)

    def legal_mask(self) -> np.ndarray:
        return (self.stones.ravel() == 0)

    def play(self, move: int) -> None:
        r, c = divmod(int(move), self.n)
        if self.game_over:
            raise ValueError("Ván đã kết thúc")
        if self.stones[r, c] != 0:
            raise ValueError(f"Ô ({r},{c}) đã có quân")
        self.stones[r, c] = self.to_play
        self.moves.append(int(move))
        line = self._check_win(r, c)
        if line:
            self.winner, self.win_line = self.to_play, line
        elif len(self.moves) == self.n * self.n:
            self.winner = 0
        self.to_play = -self.to_play

    @classmethod
    def from_moves(cls, moves, cfg: GameConfig | None = None) -> "Board":
        b = cls(cfg)
        for m in moves:
            b.play(m)
        return b

    # ------------------------------------------------------------------ luật thắng
    def _check_win(self, r: int, c: int) -> list[int]:
        """Chỉ cần kiểm tra 4 hướng đi qua nước vừa đánh -> O(1) thay vì quét cả bàn."""
        p, n, k = self.stones[r, c], self.n, self.cfg.n_in_row
        for dr, dc in DIRECTIONS:
            cells = [(r, c)]
            ends_blocked = 0
            for sign in (1, -1):
                rr, cc = r + sign * dr, c + sign * dc
                while 0 <= rr < n and 0 <= cc < n and self.stones[rr, cc] == p:
                    cells.append((rr, cc))
                    rr, cc = rr + sign * dr, cc + sign * dc
                if 0 <= rr < n and 0 <= cc < n and self.stones[rr, cc] == -p:
                    ends_blocked += 1
            if len(cells) >= k:
                if self.cfg.block_two_ends and ends_blocked == 2:
                    continue                       # caro VN: bị chặn 2 đầu -> không tính
                return sorted(x * n + y for x, y in cells)
        return []

    # ------------------------------------------------------------------ mã hoá cho mạng
    def encode(self) -> np.ndarray:
        """
        Trả về tensor (2H+1, N, N) float32, nhìn từ góc người SẮP ĐI:
          plane 2k   : quân đối thủ, bỏ đi k nước gần nhất của đối thủ   (k = 0..H-1)
          plane 2k+1 : quân của mình, bỏ đi k nước gần nhất của mình
          plane 2H   : toàn 1 nếu người sắp đi là Đen (đi trước), ngược lại toàn 0
        => mạng "nhìn thấy" H bước lịch sử giống AlphaGo Zero (dùng phép trừ thay vì snapshot).

        Lưu ý: hàng được LẬT DỌC ở cuối (`[:, ::-1, :]`) để khớp đúng cách model public
        được train. Đầu ra policy vẫn đánh số theo `move = r*N + c` bình thường.
        """
        H, n = self.cfg.history, self.n
        planes = np.zeros((2 * H + 1, n, n), dtype=np.float32)
        me = self.to_play
        mine = (self.stones == me).astype(np.float32)
        theirs = (self.stones == -me).astype(np.float32)
        # Nước gần nhất là của đối thủ: moves[-1], moves[-3], ... ; của mình: moves[-2], moves[-4], ...
        opp_recent = self.moves[::-1][0::2]
        my_recent = self.moves[::-1][1::2]
        for k in range(H):
            planes[2 * k] = theirs
            planes[2 * k + 1] = mine
            for m in opp_recent[:k]:
                planes[2 * k][divmod(m, n)] = 0.0
            for m in my_recent[:k]:
                planes[2 * k + 1][divmod(m, n)] = 0.0
        if len(self.moves) % 2 == 0:
            planes[2 * H] = 1.0
        return np.ascontiguousarray(planes[:, ::-1, :])

    # ------------------------------------------------------------------ hiển thị
    def __str__(self) -> str:
        sym = {1: "X", -1: "O", 0: "."}
        head = "   " + " ".join(f"{c:x}" for c in range(self.n))
        rows = [f"{r:2d} " + " ".join(sym[int(v)] for v in self.stones[r]) for r in range(self.n)]
        return "\n".join([head] + rows)


# ---------------------------------------------------------------------- đối xứng
def get_symmetries(planes: np.ndarray, pi: np.ndarray):
    """
    Bàn cờ có 8 phép đối xứng (4 phép xoay x 2 phép lật) -> mỗi mẫu train thành 8 mẫu.
    `planes` ở hệ toạ độ đã lật dọc (xem Board.encode), `pi` ở hệ toạ độ bàn cờ thường,
    nên ta lật planes về hệ thường, biến đổi cả hai giống nhau, rồi lật lại.
    """
    n = planes.shape[-1]
    p_board = planes[:, ::-1, :]
    pi_board = pi.reshape(n, n)
    out = []
    for k in range(4):
        for flip in (False, True):
            s = np.rot90(p_board, k, axes=(1, 2))
            q = np.rot90(pi_board, k)
            if flip:
                s, q = s[:, :, ::-1], q[:, ::-1]
            out.append((np.ascontiguousarray(s[:, ::-1, :]), np.ascontiguousarray(q).ravel()))
    return out
