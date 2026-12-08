/*
 * engine.js — Bản JavaScript của game.py + mcts.py để AI chạy NGAY TRONG TRÌNH DUYỆT
 * (dùng ONNX Runtime Web đọc model.onnx). Nhờ vậy Space tĩnh trên Hugging Face chạy được
 * mà không cần server Python. Logic giống hệt bản Python — đọc song song để đối chiếu.
 *
 * API giống server Python (play.py):
 *   await Engine.init(url)                 -> nạp model
 *   await Engine.move(moves, level)        -> {move, ai_value, dist, playouts, think_ms, winner, win_line, to_play}
 *   await Engine.hint(moves)               -> {move, value, dist, ...}
 *   Engine.status(moves)                   -> {winner, win_line, to_play}
 */
(function () {
  const N = 15, NN = N * N, H = 4, PLANES = 2 * H + 1;
  const LEVELS = { easy: 0, medium: 64, hard: 200, master: 400 };
  const C_PUCT = 5.0, BATCH = 8, VL = 1.0;
  const DIRS = [[0, 1], [1, 0], [1, 1], [1, -1]];

  // ------------------------------------------------------------------ Board (game.py)
  class Board {
    constructor() { this.stones = new Int8Array(NN); this.moves = []; this.toPlay = 1; this.winner = null; this.winLine = []; }
    static fromMoves(moves) {
      const b = new Board();
      for (const m of moves) b.play(m);
      return b;
    }
    copy() {
      const b = new Board();
      b.stones.set(this.stones); b.moves = this.moves.slice();
      b.toPlay = this.toPlay; b.winner = this.winner; b.winLine = this.winLine;
      return b;
    }
    play(m) {
      if (this.winner !== null) throw new Error("Ván đã kết thúc");
      if (!(m >= 0 && m < NN) || this.stones[m] !== 0) throw new Error("Nước đi không hợp lệ: " + m);
      this.stones[m] = this.toPlay; this.moves.push(m);
      const line = this.checkWin(m);
      if (line.length) { this.winner = this.toPlay; this.winLine = line; }
      else if (this.moves.length === NN) this.winner = 0;
      this.toPlay = -this.toPlay;
    }
    checkWin(m) {
      const r = Math.floor(m / N), c = m % N, p = this.stones[m];
      for (const [dr, dc] of DIRS) {
        const cells = [m];
        for (const s of [1, -1]) {
          let rr = r + s * dr, cc = c + s * dc;
          while (rr >= 0 && rr < N && cc >= 0 && cc < N && this.stones[rr * N + cc] === p) {
            cells.push(rr * N + cc); rr += s * dr; cc += s * dc;
          }
        }
        if (cells.length >= 5) return cells.sort((a, b) => a - b);
      }
      return [];
    }
    legalMoves() { const out = []; for (let i = 0; i < NN; i++) if (this.stones[i] === 0) out.push(i); return out; }
    // Giống Board.encode(): 9 plane, góc nhìn người sắp đi, hàng lật dọc.
    encode(out, offset) {
      const me = this.toPlay, rev = this.moves.slice().reverse();
      const opp = rev.filter((_, i) => i % 2 === 0), mine = rev.filter((_, i) => i % 2 === 1);
      const set = (plane, m, v) => { const r = Math.floor(m / N), c = m % N; out[offset + plane * NN + (N - 1 - r) * N + c] = v; };
      for (let k = 0; k < H; k++) {
        for (let i = 0; i < NN; i++) {
          if (this.stones[i] === -me) set(2 * k, i, 1);
          else if (this.stones[i] === me) set(2 * k + 1, i, 1);
        }
        for (const m of opp.slice(0, k)) set(2 * k, m, 0);
        for (const m of mine.slice(0, k)) set(2 * k + 1, m, 0);
      }
      if (this.moves.length % 2 === 0) out.fill(1, offset + 2 * H * NN, offset + PLANES * NN);
    }
  }

  // ------------------------------------------------------------------ mạng (ONNX Runtime Web)
  let session = null;
  async function predict(boards) {
    const B = boards.length, data = new Float32Array(B * PLANES * NN);
    boards.forEach((b, i) => b.encode(data, i * PLANES * NN));
    const res = await session.run({ x: new ort.Tensor("float32", data, [B, PLANES, N, N]) });
    const lp = res.log_p.data, v = res.v.data, out = [];
    for (let i = 0; i < B; i++) {
      const p = new Float32Array(NN); let s = 0;
      for (let j = 0; j < NN; j++) if (boards[i].stones[j] === 0) { p[j] = Math.exp(lp[i * NN + j]); s += p[j]; }
      for (let j = 0; j < NN; j++) p[j] = s > 1e-8 ? p[j] / s : (boards[i].stones[j] === 0 ? 1 : 0);
      out.push({ p, v: v[i] });
    }
    return out;
  }

  // ------------------------------------------------------------------ MCTS (mcts.py)
  class Node {
    constructor() { this.moves = null; this.P = null; this.N = null; this.W = null; this.children = new Map(); this.terminal = null; }
    get expanded() { return this.moves !== null; }
    expand(moves, p) {
      this.moves = moves; this.P = Float64Array.from(moves, (m) => p[m]);
      this.N = new Float64Array(moves.length); this.W = new Float64Array(moves.length);
    }
    select() {
      let total = 0, wsum = 0;
      for (let a = 0; a < this.N.length; a++) { total += this.N[a]; wsum += this.W[a]; }
      const sq = Math.sqrt(total + 1e-8);
      const fpu = total > 0 ? wsum / total : 0;   // FPU: nhánh chưa thăm lấy Q trung bình của nút (xem mcts.py)
      let best = 0, bestS = -Infinity;
      for (let a = 0; a < this.moves.length; a++) {
        const q = this.N[a] > 0 ? this.W[a] / this.N[a] : fpu;
        const s = q + C_PUCT * this.P[a] * sq / (1 + this.N[a]);
        if (s > bestS) { bestS = s; best = a; }
      }
      return best;
    }
  }

  async function search(rootBoard, nPlayout) {
    const root = new Node();
    const [r0] = await predict([rootBoard]);
    root.expand(rootBoard.legalMoves(), r0.p);
    let done = 0;
    while (done < nPlayout) {
      const k = Math.min(BATCH, nPlayout - done), pending = [];
      for (let i = 0; i < k; i++) {
        let node = root; const board = rootBoard.copy(), path = [];
        while (node.expanded && node.terminal === null) {                  // 1. SELECT
          const a = node.select();
          path.push([node, a]); node.N[a] += VL; node.W[a] -= VL;          // virtual loss
          board.play(node.moves[a]);
          if (!node.children.has(a)) node.children.set(a, new Node());
          node = node.children.get(a);
        }
        if (board.winner !== null && node.terminal === null) node.terminal = board.winner === 0 ? 0 : -1;
        pending.push([path, node, board]);
      }
      const toEval = [], seen = new Set();                                 // 2+3. EXPAND & EVALUATE
      for (const [, node, board] of pending)
        if (node.terminal === null && !node.expanded && !seen.has(node)) { seen.add(node); toEval.push([node, board]); }
      const values = new Map();
      if (toEval.length) {
        const res = await predict(toEval.map(([, b]) => b));
        toEval.forEach(([node, board], i) => { node.expand(board.legalMoves(), res[i].p); values.set(node, res[i].v); });
      }
      for (const [path, node] of pending) {                                // 4. BACKUP
        let v = node.terminal !== null ? node.terminal : (values.get(node) || 0);
        for (let j = path.length - 1; j >= 0; j--) {
          const [parent, a] = path[j];
          v = -v; parent.N[a] += 1 - VL; parent.W[a] += v + VL;
        }
      }
      done += k;
    }
    const dist = new Float32Array(NN); let total = 0, wsum = 0;
    root.moves.forEach((m, a) => { dist[m] = root.N[a]; total += root.N[a]; wsum += root.W[a]; });
    for (let j = 0; j < NN; j++) dist[j] /= total;
    return { dist, value: total > 0 ? wsum / total : r0.v };
  }

  const argmax = (arr) => { let b = 0; for (let i = 1; i < arr.length; i++) if (arr[i] > arr[b]) b = i; return b; };
  const status = (board) => ({ winner: board.winner, win_line: board.winLine, to_play: board.toPlay });

  window.Engine = {
    async init(url) {
      // đa luồng WASM chỉ chạy khi trang được "cross-origin isolated", nếu không thì 1 luồng
      ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
      session = await ort.InferenceSession.create(url, { executionProviders: ["wasm"] });
      return { board_size: N, levels: LEVELS, blocks: 19, channels: 64 };
    },
    status(moves) { return status(Board.fromMoves(moves)); },
    async move(moves, level) {
      const board = Board.fromMoves(moves);
      if (board.winner !== null) return { move: null, ...status(board) };
      const n = LEVELS[level] ?? LEVELS.hard, t = performance.now();
      let dist, value;
      if (n === 0) { const [r] = await predict([board]); dist = r.p; value = r.v; }
      else ({ dist, value } = await search(board, n));
      const move = argmax(dist);
      board.play(move);
      return { move, ai_value: value, dist: Array.from(dist, (x) => Math.round(x * 1e4) / 1e4),
               playouts: n, think_ms: Math.round(performance.now() - t), ...status(board) };
    },
    async hint(moves) {
      const board = Board.fromMoves(moves);
      if (board.winner !== null) return { move: null, ...status(board) };
      const [r] = await predict([board]);
      return { move: argmax(r.p), value: r.v, dist: Array.from(r.p), ...status(board) };
    },
  };
})();
