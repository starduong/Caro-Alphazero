"""
play.py — Giao diện chơi với AI trên trình duyệt (FastAPI + HTML/JS thuần, không cần build).

Chạy local:   python play.py                 -> mở http://localhost:7860
Chơi terminal: python play.py --cli

Server KHÔNG lưu trạng thái: trình duyệt gửi toàn bộ danh sách nước đi mỗi lần,
server dựng lại Board, chạy MCTS và trả về nước đi + "suy nghĩ" của AI.
=> deploy lên Hugging Face Spaces (Docker) rất đơn giản, nhiều người chơi cùng lúc không đụng nhau.
"""
import argparse
import os
import threading
import time
from collections import OrderedDict

import numpy as np
import torch

from config import PRETRAINED_PATH, ROOT
from game import Board
from mcts import MCTS
from model import NetWrapper

LEVELS = {            # tên mức -> số playout (0 = chỉ dùng mạng, không tìm kiếm)
    "easy": 0,
    "medium": 64,
    "hard": 200,
    "master": 400,
}

_net: NetWrapper | None = None
_lock = threading.Lock()   # 1 request dùng CPU tại 1 thời điểm (CPU nhỏ trên HF Spaces)


def get_net() -> NetWrapper:
    global _net
    if _net is None:
        _net = NetWrapper.load(os.environ.get("MODEL_PATH", PRETRAINED_PATH), device="cpu")
    return _net


# Tái sử dụng cây tìm kiếm giữa các nước: sau khi AI đi, lưu cây con (gốc = thế cờ sau nước AI).
# Khi người chơi đi tiếp, ta bước xuống thêm 1 tầng -> các lượt thăm đã có được dùng lại.
# Server không lưu trạng thái người chơi, nên tra cứu theo chuỗi nước đi (LRU nhỏ, nhiều ván cùng lúc vẫn ổn).
_trees: "OrderedDict[tuple, MCTS]" = OrderedDict()
MAX_TREES = 32


def _get_tree(net: NetWrapper, moves: list[int]) -> MCTS:
    key = tuple(moves[:-1])
    mcts = _trees.pop(key, None) if moves else None
    if mcts is None:
        return MCTS(net, net.cfg.mcts)
    mcts.update_with_move(moves[-1])      # nếu nhánh chưa từng được mở thì tự về cây rỗng
    return mcts


def _put_tree(moves: list[int], mcts: MCTS):
    _trees[tuple(moves)] = mcts
    while len(_trees) > MAX_TREES:
        _trees.popitem(last=False)


def think(moves: list[int], level: str) -> dict:
    """Trả về nước đi của AI cho vị trí sau `moves`, kèm phân tích."""
    net = get_net()
    board = Board.from_moves(moves, net.cfg.game)
    if board.game_over:
        return {"move": None, **status(board)}
    n_playout = LEVELS.get(level, LEVELS["hard"])
    t = time.time()
    playouts = 0
    with _lock:
        forced = board.forced_move()
        if forced is not None:
            # thắng ngay / bắt buộc chặn: trả lời tức thì
            move = forced
            dist = np.zeros(board.n * board.n); dist[move] = 1.0
            value = 1.0 if board.is_winning_move(move, board.to_play) else float(
                net.predict(board.encode()[None], board.legal_mask()[None])[1][0])
        elif n_playout == 0:
            probs, values = net.predict(board.encode()[None], board.legal_mask()[None])
            dist, value = probs[0], float(values[0])
            move = int(np.argmax(dist))
        else:
            mcts = _get_tree(net, moves)
            reused = int(mcts.root.N.sum()) if mcts.root.expanded else 0
            visits = mcts.search(board, n_playout)
            playouts = int(visits.sum()) - reused       # số lượt mô phỏng thực sự chạy lần này
            dist = visits / visits.sum()
            move = int(np.argmax(visits))
            value = mcts.root_value()
            mcts.update_with_move(move)
            _put_tree(moves + [move], mcts)
    board.play(move)
    return {
        "move": move,
        "ai_value": value,                          # ∈[-1,1], góc nhìn AI (trước khi đi)
        "dist": np.round(dist, 4).tolist(),         # phân phối AI cân nhắc (heatmap)
        "playouts": playouts,
        "forced": forced is not None,
        "think_ms": int((time.time() - t) * 1000),
        **status(board),
    }


def hint(moves: list[int]) -> dict:
    net = get_net()
    board = Board.from_moves(moves, net.cfg.game)
    if board.game_over:
        return {"move": None, **status(board)}
    with _lock:
        probs, values = net.predict(board.encode()[None], board.legal_mask()[None])
    return {"move": int(np.argmax(probs[0])), "value": float(values[0]),
            "dist": np.round(probs[0], 4).tolist(), **status(board)}


def status(board: Board) -> dict:
    return {"winner": board.winner, "win_line": board.win_line, "to_play": board.to_play}


# ---------------------------------------------------------------------- web server
def create_app():
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles
    from pydantic import BaseModel

    app = FastAPI(title="Caro AlphaZero")
    web = os.path.join(ROOT, "web")

    class Req(BaseModel):
        moves: list[int] = []
        level: str = "hard"

    @app.get("/")
    def index():
        return FileResponse(os.path.join(web, "index.html"))

    @app.get("/api/info")
    def info():
        cfg = get_net().cfg
        return {"board_size": cfg.game.board_size, "levels": LEVELS,
                "blocks": cfg.model.blocks, "channels": cfg.model.channels}

    @app.post("/api/move")
    def api_move(req: Req):
        try:
            return think(req.moves, req.level)
        except ValueError as e:
            raise HTTPException(400, str(e))

    @app.post("/api/hint")
    def api_hint(req: Req):
        try:
            return hint(req.moves)
        except ValueError as e:
            raise HTTPException(400, str(e))

    @app.post("/api/status")
    def api_status(req: Req):
        try:
            return status(Board.from_moves(req.moves, get_net().cfg.game))
        except ValueError as e:
            raise HTTPException(400, str(e))

    # các file tĩnh khác trong web/ (engine.js, model.onnx) — đặt SAU các route /api
    app.mount("/", StaticFiles(directory=web), name="web")
    return app


# ---------------------------------------------------------------------- chơi trên terminal
def cli(level: str):
    net = get_net()
    board = Board(net.cfg.game)
    human = 1 if input("Bạn đi trước? (y/n) ").strip().lower() != "n" else -1
    while not board.game_over:
        print(board)
        if board.to_play == human:
            try:
                r, c = map(int, input("Nhập 'hàng cột' (vd: 7 7): ").split())
                board.play(r * board.n + c)
            except (ValueError, IndexError) as e:
                print("Nước không hợp lệ:", e)
        else:
            res = think(board.moves, level)
            print(f"AI đi {divmod(res['move'], board.n)}  ({res['think_ms']} ms, "
                  f"AI tự đánh giá {(res['ai_value'] + 1) / 2:.0%})")
            board.play(res["move"])
    print(board)
    print("Hoà!" if board.winner == 0 else ("Bạn thắng!" if board.winner == human else "AI thắng!"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", action="store_true")
    ap.add_argument("--level", default="hard", choices=list(LEVELS))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 7860)))
    args = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    if args.cli:
        cli(args.level)
    else:
        import uvicorn
        get_net()   # load model trước khi nhận request
        print(f"Mở trình duyệt: http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{args.port}")
        uvicorn.run(create_app(), host=args.host, port=args.port)
