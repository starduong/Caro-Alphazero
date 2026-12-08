---
license: other
library_name: pytorch
pipeline_tag: reinforcement-learning
tags:
  - alphazero
  - gomoku
  - caro
  - board-games
  - mcts
---

# Caro / Gomoku 15×15 — AlphaZero policy-value network (PyTorch)

A ResNet policy-value network for free-style Gomoku (5 in a row, 15×15), trained by
AlphaZero-style self-play. This repo contains the **original weights converted to PyTorch**.
They were not retrained.

- **Original training & weights:** [initial-h/AlphaZero_Gomoku_MPI](https://github.com/initial-h/AlphaZero_Gomoku_MPI),
  published as `model_15_15_5` in [deep-reinforcement-learning-book/Chapter15-AlphaZero](https://github.com/deep-reinforcement-learning-book/Chapter15-AlphaZero) (TensorFlow/TensorLayer).
- **Conversion:** TF checkpoint → PyTorch `state_dict` (no TensorFlow needed, see `tools/convert_tf_to_torch.py`).
  It was checked on tactical positions: the model finds immediate wins in all four directions.
- **License:** the original repositories do not include a license file. All credit goes to the original authors.
  This copy is for research and education.

## Architecture

| | |
|---|---|
| Input | 9 × 15 × 15: 4 history planes per player plus 1 side-to-move plane, zero-padded to 19×19 |
| Body | 1×1 conv (64), then 19 residual blocks (64 filters, 3×3) |
| Policy head | 1×1 conv (2), BN, ReLU, FC → 225, log-softmax |
| Value head | 1×1 conv (1), BN, ReLU, FC 256, ReLU, FC 1, tanh |
| Parameters | 1.66 M |

## Usage

```python
from model import NetWrapper          # from the companion code repo / Space
from game import Board
net = NetWrapper.load("caro15_alphazero.pt", device="cpu")
b = Board.from_moves([112])           # move = row*15 + col; 112 = center
probs, value = net.predict(b.encode()[None], b.legal_mask()[None])
```

Note: `Board.encode()` flips rows vertically to match the original training layout. The policy output uses `row*15+col` indexing.

## Strength (quick check, CPU)

- Raw network (argmax policy, no search) vs a pattern-scoring heuristic bot: **4–0**
- MCTS 200 playouts vs heuristic bot: **4–0**
