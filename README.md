---
title: Caro AlphaZero
emoji: ⚫
colorFrom: indigo
colorTo: blue
sdk: static
app_file: web/index.html
pinned: false
short_description: Play 15x15 Gomoku against an AlphaZero AI (ResNet + MCTS)
---

# Caro AlphaZero 15×15

A compact, readable implementation of **AlphaZero** for Caro / Gomoku (five in a row on a 15×15 board), written in PyTorch for learning and experimentation.

The project contains the full AlphaZero pipeline (self-play, training, evaluation), a pretrained 15×15 network, and a web UI where the AI runs directly in the browser.

<p>
  <a href="https://huggingface.co/spaces/star092304/caro-alphazero"><b>▶ Play online</b></a> ·
  <a href="https://huggingface.co/star092304/caro15-alphazero">Model on Hugging Face</a> ·
  <a href="https://github.com/starduong/Caro-Alphazero">Source on GitHub</a>
</p>

## Features

- **Complete AlphaZero loop:** multi-process self-play, replay buffer with 8-fold symmetry augmentation, policy-value training, and arena-based model selection.
- **PUCT Monte Carlo Tree Search** with Dirichlet noise, batched neural-network inference with virtual loss, first-play urgency (FPU), tree reuse, and early stopping.
- **Pretrained 15×15 network:** a 19-block × 64-filter ResNet (1.66M parameters), shipped as PyTorch and ONNX.
- **Evaluation tools:** model-vs-model arenas, a pattern-based heuristic baseline bot, and Elo estimation.
- **Modern web UI:** win-probability bar, a heatmap of the AI's search, hints, undo, and shareable positions (the game is stored in the URL).
- **Runs anywhere:** a local FastAPI server (PyTorch), or fully client-side in the browser through ONNX Runtime Web (WebGPU or multi-threaded WASM).

## Quick start

```bash
pip install -r requirements.txt

python play.py          # web UI at http://localhost:7860
python play.py --cli    # play in the terminal
```

Requirements: Python 3.10+, PyTorch 2.1+. A GPU is optional; everything runs on CPU.

## Project structure

```
caro-alphazero/
├── config.py            # Board size, network size, MCTS and training hyperparameters
├── game.py              # Rules, win detection, state encoding, 8-fold symmetries
├── model.py             # ResNet policy-value network; checkpoint save/load
├── mcts.py              # PUCT search, Dirichlet noise, batched inference, virtual loss
├── selfplay.py          # Self-play game generation (multiprocessing)
├── train.py             # Training loop, replay buffer, checkpoints, best-model gating
├── evaluate.py          # Arenas between players, heuristic baseline, Elo
├── bots/heuristic.py    # Pattern-scoring baseline bot
├── play.py              # FastAPI server and terminal client
├── web/
│   ├── index.html       # Web UI (plain HTML/CSS/JS, no build step)
│   ├── engine.js        # JavaScript port of game.py + mcts.py for in-browser play
│   ├── model.onnx       # ONNX model, dynamic batch (WASM / CPU)
│   ├── model_b8.onnx    # ONNX model, fixed batch of 8 (WebGPU)
│   └── coi-serviceworker.js  # Enables multi-threaded WASM on static hosting
├── models/
│   ├── caro15_alphazero.pt   # Pretrained 15×15 weights (PyTorch)
│   └── MODEL_CARD.md
├── tools/
│   ├── tf_ckpt_reader.py       # Reads TensorFlow checkpoints without TensorFlow
│   ├── convert_tf_to_torch.py  # TensorFlow → PyTorch weight conversion
│   ├── export_onnx.py          # PyTorch → ONNX export with output verification
│   └── deploy_hf.py            # Publishes the Space and model to Hugging Face
├── Dockerfile
└── requirements.txt
```

## Usage

### Evaluate

```bash
# Pretrained model with MCTS vs the heuristic bot
python evaluate.py --games 10 --playout 200

# Raw policy network (no search) vs the heuristic bot
python evaluate.py --a-raw --games 10

# Compare two checkpoints
python evaluate.py --a checkpoints/best.pt --b models/caro15_alphazero.pt --games 20
```

### Self-play

```bash
python selfplay.py --games 1 --playout 100            # print one self-play game
python selfplay.py --games 8 --playout 200 --workers 4
```

### Train

```bash
# Train from scratch on a 9×9 board with a small network (CPU-friendly; visible progress within hours)
python train.py --small --workers 4

# Fine-tune the pretrained 15×15 model (a GPU is recommended)
python train.py --init models/caro15_alphazero.pt

# Resume from the latest checkpoint
python train.py --resume checkpoints/latest.pt
```

Useful flags: `--iterations`, `--games`, `--playout`, `--workers`, `--eval-every`, `--eval-games`. All defaults are in `config.py`.

## How it works

| Component | Details |
|---|---|
| **State encoding** | 9 planes of 15×15: four history steps per player and one side-to-move plane (`Board.encode`). |
| **Network** | 1×1 conv stem → 19 residual blocks (64 filters) → policy head (225 logits) and value head (tanh). |
| **Search** | PUCT: `Q(s,a) + c_puct · P(s,a) · √N(s) / (1 + N(s,a))`, with `c_puct = 5`. |
| **Self-play target** | Each move yields `(s, π, z)`: π is the MCTS visit distribution and z is the game result. |
| **Loss** | `(z − v)² − πᵀ log p + c‖θ‖²`, as in AlphaGo Zero. |
| **Gating** | A new model replaces the best model only if it wins at least 55% of evaluation games. |

### Suggested reading order

1. `config.py`: all hyperparameters in one place.
2. `game.py`: rules, `Board.encode()`, and `get_symmetries()`.
3. `model.py`: the residual tower and the two output heads.
4. `mcts.py`: start with `_run_batch()`, which runs the four phases SELECT → EXPAND → EVALUATE → BACKUP.
5. `selfplay.py` → `train.py` → `evaluate.py`: how the training loop fits together.

## Performance

Average time per AI move at the *Hard* level (200 simulations):

| Runtime | Baseline | Optimized |
|---|---:|---:|
| Local server (`play.py`, PyTorch CPU) | 1.4 s | **0.76 s** |
| Browser, single-threaded WASM | 7.4 s | **3.8 s** |
| Browser, multi-threaded WASM | – | **1.9 s** |
| Browser, WebGPU | – | **0.8 s** |

Optimizations:

- **Forced moves:** an immediate win, or a block of the opponent's five, is played without searching (`Board.forced_move`).
- **Early stopping:** the search ends once the leading move can no longer be overtaken. This is disabled during self-play so the training targets are unchanged.
- **Tree reuse:** the subtree below the chosen move is kept for the next turn.
- **First-play urgency:** unvisited moves start at the node's mean value instead of 0, so the search doesn't waste simulations in losing positions.
- **Backend selection in the browser:** WebGPU and WASM are each checked against reference outputs at startup, and the faster valid one is used.
  - ONNX Runtime Web 1.20 returns incorrect WebGPU results for dynamic batches larger than 1, so WebGPU uses the fixed-batch model.
  - int8 quantization was tested and rejected: it was 1.7× faster but lost 3–7 to the fp32 model.

## Deployment

### Hugging Face Spaces

```bash
pip install huggingface_hub
hf auth login
python tools/deploy_hf.py --space <user>/caro-alphazero --model-repo <user>/caro15-alphazero
```

The Space uses the free **Static** SDK. Hugging Face serves only the files in `web/`, and the network and MCTS run in the visitor's browser.

When the page is served by `python play.py`, the UI detects the local API and uses the PyTorch backend instead.

For the fastest in-browser play, open the Space at its direct URL (`https://<user>-caro-alphazero.static.hf.space`) rather than through the embedded frame. Multi-threading is only available on the direct URL.

### Docker

```bash
docker build -t caro-alphazero .
docker run -p 7860:7860 caro-alphazero
```

### Regenerating the ONNX models

```bash
pip install onnx onnxruntime
python tools/export_onnx.py                          # from models/caro15_alphazero.pt
python tools/export_onnx.py --model checkpoints/best.pt
```

## Rules

The game uses free-style Gomoku rules: five or more stones in a row wins. The Vietnamese "blocked at both ends" rule is available as `GameConfig.block_two_ends`. The pretrained model was trained without it.
