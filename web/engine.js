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
  let session = null, fixedBatch = 0;   // fixedBatch > 0: model batch cố định (bản WebGPU), đệm thêm bàn trống
  async function predict(boards) {
    const B = boards.length, BB = fixedBatch ? Math.max(B, fixedBatch) : B;
    if (fixedBatch && B > fixedBatch) {      // lớn hơn batch cố định -> chia nhỏ
      const out = [];
      for (let i = 0; i < B; i += fixedBatch) out.push(...await predict(boards.slice(i, i + fixedBatch)));
      return out;
    }
    const data = new Float32Array(BB * PLANES * NN);
    boards.forEach((b, i) => b.encode(data, i * PLANES * NN));
    const res = await session.run({ x: new ort.Tensor("float32", data, [BB, PLANES, N, N]) });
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

  // Chạy MCTS tới khi gốc có tổng nPlayout lượt thăm (cây tái sử dụng thì tính cả lượt cũ).
  // Dừng sớm khi nước dẫn đầu không thể bị vượt (giống mcts.py, early_stop).
  async function search(rootBoard, root, nPlayout, onProgress) {
    if (!root.expanded) {
      const [r0] = await predict([rootBoard]);
      root.expand(rootBoard.legalMoves(), r0.p);
    }
    let done = 0; for (const n of root.N) done += n;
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
      if (onProgress) onProgress(done / nPlayout);
      if (root.N.length > 1) {                                             // dừng sớm
        let b1 = 0, b2 = 0;
        for (const n of root.N) { if (n > b1) { b2 = b1; b1 = n; } else if (n > b2) b2 = n; }
        if (b1 - b2 > nPlayout - done) break;
      }
    }
    const dist = new Float32Array(NN); let total = 0, wsum = 0;
    root.moves.forEach((m, a) => { dist[m] = root.N[a]; total += root.N[a]; wsum += root.W[a]; });
    for (let j = 0; j < NN; j++) dist[j] /= total;
    return { dist, value: total > 0 ? wsum / total : 0, total };
  }

  // Nước bắt buộc (giống Board.forced_move trong game.py): thắng ngay, hoặc chặn đối thủ sắp thắng.
  function forcedMove(board) {
    if (board.moves.length < 7) return null;
    const cand = [];
    for (let m = 0; m < NN; m++) {
      if (board.stones[m] !== 0) continue;
      const r = Math.floor(m / N), c = m % N;
      let near = false;
      for (let dr = -1; dr <= 1 && !near; dr++)
        for (let dc = -1; dc <= 1; dc++) {
          const rr = r + dr, cc = c + dc;
          if (rr >= 0 && rr < N && cc >= 0 && cc < N && board.stones[rr * N + cc] !== 0) { near = true; break; }
        }
      if (near) cand.push(m);
    }
    const wins = (m, p) => { board.stones[m] = p; const w = board.checkWin(m).length > 0; board.stones[m] = 0; return w; };
    for (const m of cand) if (wins(m, board.toPlay)) return { move: m, win: true };
    for (const m of cand) if (wins(m, -board.toPlay)) return { move: m, win: false };
    return null;
  }

  // Tái sử dụng cây giữa các nước: lưu cây con sau nước của AI, khi người chơi đi thì bước xuống 1 tầng.
  let saved = null;   // { key: "chuỗi nước đi", root: Node }
  function getTree(moves) {
    if (saved && moves.length && saved.key === moves.slice(0, -1).join(",")) {
      const root = saved.root; saved = null;
      if (root.expanded) {
        const a = root.moves.indexOf(moves[moves.length - 1]);
        if (a >= 0 && root.children.has(a)) return root.children.get(a);
      }
    }
    return new Node();
  }
  function keepTree(moves, root, move) {
    const a = root.moves.indexOf(move);
    saved = a >= 0 && root.children.has(a) ? { key: moves.concat([move]).join(","), root: root.children.get(a) } : null;
  }

  const argmax = (arr) => { let b = 0; for (let i = 1; i < arr.length; i++) if (arr[i] > arr[b]) b = i; return b; };
  const status = (board) => ({ winner: board.winner, win_line: board.winLine, to_play: board.toPlay });

  // Tạo session với 1 backend, kiểm tra kết quả đúng (so với giá trị PyTorch trên bàn trống) và đo tốc độ.
  // Kiểm tra 2 thế cờ trong CÙNG 1 batch với kết quả PyTorch (bắt được lỗi kiểu "batch > 1 tính sai").
  async function tryBackend(model, ep, batch) {
    const t0 = performance.now();
    const s = await ort.InferenceSession.create(model, { executionProviders: [ep], graphOptimizationLevel: "all" });
    session = s; fixedBatch = batch;
    const [r1, r2] = await predict([new Board(), Board.fromMoves([112, 113])]);
    const ok = argmax(r1.p) === 112 && Math.abs(r1.v - 0.7385) < 0.02 &&
               argmax(r2.p) === 128 && Math.abs(r2.p[128] - 0.3894) < 0.02 && Math.abs(r2.v - 0.7638) < 0.02;
    if (!ok) throw new Error(ep + " cho kết quả sai");
    const boards = Array.from({ length: BATCH }, () => Board.fromMoves([112, 113, 97]));
    await predict(boards);
    const t = performance.now(); await predict(boards); await predict(boards);
    return { session: s, batch, ms: (performance.now() - t) / 2, load: performance.now() - t0 };
  }

  window.Engine = {
    backend: "",
    // model: model batch động (WASM). gpuModel: model batch cố định 8 (WebGPU), chỉ tải khi máy có WebGPU.
    async init(model, gpuModel) {
      // Đa luồng WASM chỉ dùng được khi trang "cross-origin isolated" (coi-serviceworker.js lo việc này).
      ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
      const load = async (m) => typeof m === "string" ? new Uint8Array(await (await fetch(m)).arrayBuffer()) : m;
      const cands = [];
      if (gpuModel && "gpu" in navigator && ort.env.webgpu !== undefined) cands.push(["webgpu", gpuModel, BATCH]);
      cands.push(["wasm", model, 0]);
      let best = null;
      for (const [ep, m, batch] of cands) {
        try {
          const r = await tryBackend(await load(m), ep, batch);
          console.log(`[engine] ${ep}: ${r.ms.toFixed(0)} ms / batch ${BATCH}`);
          if (!best || r.ms < best.ms) best = { ...r, ep };
        } catch (e) { console.warn(`[engine] bỏ qua ${ep}:`, e.message || e); }
      }
      if (!best) throw new Error("không khởi tạo được ONNX Runtime");
      session = best.session; fixedBatch = best.batch;
      this.backend = best.ep === "wasm" ? `WASM ×${ort.env.wasm.numThreads} luồng` : "WebGPU";
      return { board_size: N, levels: LEVELS, blocks: 19, channels: 64, backend: this.backend };
    },
    status(moves) { return status(Board.fromMoves(moves)); },
    async move(moves, level, onProgress) {
      const board = Board.fromMoves(moves);
      if (board.winner !== null) return { move: null, ...status(board) };
      const n = LEVELS[level] ?? LEVELS.hard, t = performance.now();
      let dist, value, move, playouts = 0;
      const forced = forcedMove(board);
      if (forced) {                                         // thắng ngay / bắt buộc chặn: trả lời tức thì
        move = forced.move; dist = new Float32Array(NN); dist[move] = 1;
        value = forced.win ? 1 : (await predict([board]))[0].v;
        saved = null;
      } else if (n === 0) {
        const [r] = await predict([board]); dist = r.p; value = r.v; move = argmax(dist);
      } else {
        const root = getTree(moves);
        let reused = 0; if (root.expanded) for (const x of root.N) reused += x;
        const res = await search(board, root, n, onProgress);
        ({ dist, value } = res); playouts = res.total - reused;
        move = argmax(dist);
        keepTree(moves, root, move);
      }
      board.play(move);
      return { move, ai_value: value, dist: Array.from(dist, (x) => Math.round(x * 1e4) / 1e4),
               playouts, forced: !!forced, think_ms: Math.round(performance.now() - t), ...status(board) };
    },
    async hint(moves) {
      const board = Board.fromMoves(moves);
      if (board.winner !== null) return { move: null, ...status(board) };
      const [r] = await predict([board]);
      return { move: argmax(r.p), value: r.v, dist: Array.from(r.p), ...status(board) };
    },
  };
})();
