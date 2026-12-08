"""
config.py — Toàn bộ siêu tham số của dự án ở một chỗ.

Mẹo học: đọc file này trước, rồi đọc game.py -> model.py -> mcts.py -> selfplay.py -> train.py.
"""
from dataclasses import dataclass, field, asdict
import os
import sys

# Console Windows mặc định cp1252 -> in tiếng Việt bị lỗi. Ép UTF-8.
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.abspath(__file__))


@dataclass
class GameConfig:
    board_size: int = 15          # caro chuẩn 15x15
    n_in_row: int = 5             # 5 quân liên tiếp là thắng
    # Luật "chặn 2 đầu" kiểu caro Việt Nam: 5 quân bị chặn cả 2 đầu thì KHÔNG thắng.
    # Model public được train với luật tự do (freestyle) nên mặc định False.
    block_two_ends: bool = False
    history: int = 4              # số nước đi gần nhất mỗi bên đưa vào mạng (=> 2*history plane)

    @property
    def n_planes(self) -> int:
        return 2 * self.history + 1   # + 1 plane màu quân đang đi


@dataclass
class ModelConfig:
    # Kiến trúc trùng với model public (initial-h / Chapter15-AlphaZero, 15x15):
    channels: int = 64            # số filter mỗi lớp conv
    blocks: int = 19              # số residual block
    input_pad: int = 2            # zero-pad bàn cờ thêm 2 ô mỗi phía (15 -> 19) trước khi vào mạng
    value_hidden: int = 256       # số neuron lớp ẩn của value head


@dataclass
class MCTSConfig:
    n_playout: int = 400          # số lần mô phỏng mỗi nước đi
    c_puct: float = 5.0           # hằng số khám phá trong công thức PUCT
    dirichlet_alpha: float = 0.3  # nhiễu Dirichlet ở gốc (chỉ khi self-play)
    dirichlet_eps: float = 0.25   # tỉ lệ trộn nhiễu: P = (1-eps)*P + eps*noise
    batch_size: int = 8           # số lá đánh giá cùng lúc trong 1 lần gọi mạng (virtual loss)
    virtual_loss: float = 1.0
    temp_moves: int = 12          # số nước đầu đi theo nhiệt độ tau=1 (khám phá), sau đó tau->0
    early_stop: bool = True       # dừng tìm kiếm sớm khi nước tốt nhất đã chắc chắn (không dùng khi self-play)


@dataclass
class TrainConfig:
    iterations: int = 1000
    games_per_iter: int = 8       # số ván tự chơi mỗi vòng
    workers: int = 4              # số tiến trình self-play song song
    buffer_size: int = 100_000    # replay buffer (số mẫu, đã tính đối xứng x8)
    batch_size: int = 256
    epochs_per_iter: int = 4      # số lượt lấy mẫu buffer để train mỗi vòng
    lr: float = 1e-3
    weight_decay: float = 1e-4    # = L2 regularization c||θ||² trong paper
    checkpoint_dir: str = os.path.join(ROOT, "checkpoints")
    eval_every: int = 10          # cứ N vòng thì đấu với model tốt nhất
    eval_games: int = 20
    eval_win_rate: float = 0.55   # thắng >= 55% thì thay model tốt nhất


@dataclass
class Config:
    game: GameConfig = field(default_factory=GameConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    mcts: MCTSConfig = field(default_factory=MCTSConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self):
        return asdict(self)


# Model public đã chuyển sang PyTorch (xem tools/convert_tf_to_torch.py)
PRETRAINED_PATH = os.path.join(ROOT, "models", "caro15_alphazero.pt")


def small_config() -> Config:
    """Cấu hình nhỏ để TỰ train từ đầu trên CPU và thấy kết quả trong vài giờ (bàn 9x9)."""
    cfg = Config()
    cfg.game.board_size = 9
    cfg.model.channels = 32
    cfg.model.blocks = 4
    cfg.model.input_pad = 0
    cfg.model.value_hidden = 64
    cfg.mcts.n_playout = 200
    cfg.mcts.temp_moves = 6
    cfg.train.buffer_size = 50_000
    cfg.train.batch_size = 128
    return cfg
