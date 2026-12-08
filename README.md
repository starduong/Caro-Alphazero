---
title: Caro AlphaZero
emoji: ⚫
colorFrom: indigo
colorTo: blue
sdk: static
app_file: web/index.html
pinned: false
short_description: Chơi caro 15x15 với AI AlphaZero (ResNet + MCTS)
---

# Caro AlphaZero 15×15

Cài đặt AlphaZero cho caro (gomoku), viết bằng PyTorch để **đọc hiểu và thử nghiệm**.

- Chơi ngay: https://huggingface.co/spaces/star092304/caro-alphazero
- Model: https://huggingface.co/star092304/caro15-alphazero
- Mã nguồn: https://github.com/starduong/Caro-Alphazero
Dự án kèm một **model public đã train sẵn trên bàn 15×15**, chuyển từ TensorFlow sang PyTorch,
và một giao diện web để chơi với AI, deploy được lên Hugging Face Spaces.

## Cấu trúc

```
caro-alphazero/
├── config.py          # cỡ bàn, số mô phỏng, siêu tham số
├── game.py            # luật caro, sinh nước đi, kiểm tra thắng, mã hoá state, đối xứng x8
├── model.py           # ResNet policy + value (PyTorch), lưu/tải checkpoint
├── mcts.py            # PUCT, Dirichlet noise, batched inference + virtual loss, tái dùng cây
├── selfplay.py        # sinh ván tự chơi (đa tiến trình)
├── train.py           # vòng train chính, replay buffer, checkpoint, đấu chọn model tốt nhất
├── evaluate.py        # đấu giữa các model, đấu với bot heuristic, tính Elo
├── bots/heuristic.py  # bot chấm điểm đơn giản làm mốc so sánh
├── play.py            # server web (FastAPI) + chơi trên terminal
├── web/
│   ├── index.html     # giao diện chơi (HTML/CSS/JS thuần)
│   ├── engine.js      # bản JS của game.py + mcts.py: AI chạy ngay trong trình duyệt
│   ├── model.onnx     # model ONNX batch động (WASM/CPU)
│   ├── model_b8.onnx  # model ONNX batch cố định 8 (WebGPU)
│   └── coi-serviceworker.js  # bật đa luồng WASM trên Space tĩnh (MIT, Guido Zuidhof)
├── models/
│   ├── caro15_alphazero.pt   # model public 15x15 đã chuyển sang PyTorch (6.7 MB)
│   └── MODEL_CARD.md
├── tools/
│   ├── tf_ckpt_reader.py      # đọc checkpoint TensorFlow KHÔNG cần cài TensorFlow
│   ├── convert_tf_to_torch.py # chuyển trọng số TF -> PyTorch
│   ├── export_onnx.py         # PyTorch -> ONNX (cho web/model.onnx)
│   └── deploy_hf.py           # đăng Space + model lên Hugging Face
├── Dockerfile, requirements.txt   # cho Hugging Face Spaces
```

## Cài đặt & chạy

```bash
pip install -r requirements.txt

python play.py                 # mở http://localhost:7860 để chơi trên web
python play.py --cli           # chơi trên terminal
```

### Các thử nghiệm nên làm khi học

```bash
# 1. Model public đấu với bot heuristic (có MCTS / mạng thô)
python evaluate.py --games 10 --playout 200
python evaluate.py --a-raw --games 10

# 2. Xem model tự chơi 1 ván, in bàn cờ
python selfplay.py --games 1 --playout 100

# 3. Tự train AlphaZero từ con số 0 trên bàn 9x9 (CPU, vài giờ là thấy tiến bộ)
python train.py --small --workers 4
python evaluate.py --a checkpoints/best.pt --b heuristic --games 20

# 4. Fine-tune tiếp model 15x15 (nên có GPU)
python train.py --init models/caro15_alphazero.pt
```

## Lộ trình đọc code

1. **`config.py`**: tất cả siêu tham số.
2. **`game.py`**: chú ý `Board.encode()`. Mạng nhận 9 plane: 4 bước lịch sử cho mỗi bên và 1 plane màu quân.
   `get_symmetries()` nhân 8 dữ liệu train bằng phép xoay và lật.
3. **`model.py`**: thân ResNet và 2 đầu ra:
   policy `p` (xác suất từng nước) và value `v ∈ [-1, 1]` (kỳ vọng thắng/thua của người sắp đi).
4. **`mcts.py`**: phần quan trọng nhất. Đọc `_run_batch()` theo 4 bước SELECT → EXPAND → EVALUATE → BACKUP.
   Công thức PUCT: `Q(s,a) + c_puct · P(s,a) · √N(s) / (1 + N(s,a))`.
5. **`selfplay.py`**: mỗi nước sinh 1 mẫu `(s, π, z)`, với π là phân phối lượt thăm MCTS, z là kết quả ván.
6. **`train.py`**: loss = `(z − v)² − πᵀ log p + c‖θ‖²`, đúng như paper AlphaGo Zero.
7. **`evaluate.py`**: arena đổi màu luân phiên, quy tỉ lệ điểm ra chênh lệch Elo.

## Tốc độ (mức "Khó", trung bình mỗi nước của AI)

| Nơi chạy | Trước tối ưu | Sau tối ưu |
|---|---|---|
| `python play.py` (PyTorch CPU) | 1.4 s | **0.76 s** |
| Trình duyệt, WASM 1 luồng (Space trong khung HF) | 7.4 s | **3.8 s** |
| Trình duyệt, WASM 4 luồng (mở link Space riêng) | – | **1.9 s** |
| Trình duyệt, WebGPU | – | **0.8 s** |

Các kỹ thuật dùng (xem `mcts.py`, `play.py`, `web/engine.js`):
- **Nước bắt buộc**: thắng ngay hoặc phải chặn 5 thì đi luôn, không cần tìm kiếm (`Board.forced_move`).
- **Dừng sớm**: khi nước dẫn đầu hơn nước thứ hai nhiều hơn số lượt mô phỏng còn lại thì dừng (không dùng khi self-play).
- **Tái sử dụng cây**: cây con sau nước của AI được giữ lại cho lượt tiếp theo.
- **FPU**: nhánh chưa thăm được gán Q = giá trị trung bình của nút, thay vì 0.
- **Trình duyệt**: tự chọn WebGPU hoặc WASM, mỗi backend được kiểm tra đúng kết quả trước khi dùng.
  Đa luồng được bật bằng service worker. Đã thử lượng tử hoá int8 (nhanh 1.7×) nhưng thua bản fp32 3–7, nên không dùng.

## Về model đã train sẵn

- Nguồn: [initial-h/AlphaZero_Gomoku_MPI](https://github.com/initial-h/AlphaZero_Gomoku_MPI), bản 15×15 được đăng trong
  [deep-reinforcement-learning-book/Chapter15-AlphaZero](https://github.com/deep-reinforcement-learning-book/Chapter15-AlphaZero) (thư mục `model_15_15_5`).
- Kiến trúc: ResNet 19 block × 64 filter, 1.66 triệu tham số. Luật **tự do** (5 quân trở lên là thắng, không xét chặn 2 đầu).
- Chuyển đổi: `tools/convert_tf_to_torch.py`. Đây là ví dụ hay về các bẫy khi chuyển TF → PyTorch:
  thứ tự trục kernel, thứ tự flatten NHWC/NCHW, epsilon của BatchNorm.
- Hai repo gốc **không ghi license**. Mọi công sức train thuộc về tác giả gốc; bản này dùng để học và nghiên cứu.

## Deploy lên Hugging Face

```bash
pip install huggingface_hub
huggingface-cli login
python tools/deploy_hf.py --space <user>/caro-alphazero --model-repo <user>/caro15-alphazero
```

Space là loại **Static** (miễn phí): HF chỉ phục vụ file tĩnh trong `web/`, còn AI (mạng ONNX + MCTS viết bằng JS)
chạy ngay trên máy người chơi qua ONNX Runtime Web. Khi chạy local bằng `python play.py`, giao diện tự nhận ra
có server và dùng PyTorch thay cho JS.
`Dockerfile` vẫn giữ lại để chạy bằng Docker, hoặc dùng cho Docker Space nếu tài khoản có gói PRO.
