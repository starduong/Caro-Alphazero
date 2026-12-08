"""
Đăng dự án lên Hugging Face:
  - Space (Docker)  : giao diện chơi web, ai cũng vào chơi được
  - Model repo      : file trọng số + model card (tuỳ chọn)

Chuẩn bị (1 lần):
    pip install huggingface_hub
    huggingface-cli login          # dán token có quyền WRITE (https://huggingface.co/settings/tokens)

Chạy:
    python tools/deploy_hf.py --space <user>/caro-alphazero
    python tools/deploy_hf.py --space <user>/caro-alphazero --model-repo <user>/caro15-alphazero
"""
import argparse
import os
import sys

from huggingface_hub import HfApi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IGNORE = ["_download/*", "checkpoints/*", ".github/*", "**/__pycache__/*", "*.pyc", ".venv/*"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", required=True, help="vd: ten-ban/caro-alphazero")
    ap.add_argument("--model-repo", help="vd: ten-ban/caro15-alphazero (đăng riêng trọng số)")
    ap.add_argument("--private", action="store_true")
    args = ap.parse_args()

    api = HfApi()
    print("Đăng nhập với tài khoản:", api.whoami()["name"])

    if args.model_repo:
        api.create_repo(args.model_repo, repo_type="model", private=args.private, exist_ok=True)
        api.upload_file(path_or_fileobj=os.path.join(ROOT, "models", "caro15_alphazero.pt"),
                        path_in_repo="caro15_alphazero.pt", repo_id=args.model_repo)
        api.upload_file(path_or_fileobj=os.path.join(ROOT, "models", "MODEL_CARD.md"),
                        path_in_repo="README.md", repo_id=args.model_repo)
        print(f"Model: https://huggingface.co/{args.model_repo}")

    api.create_repo(args.space, repo_type="space", space_sdk="docker", private=args.private, exist_ok=True)
    api.upload_folder(folder_path=ROOT, repo_id=args.space, repo_type="space", ignore_patterns=IGNORE,
                      commit_message="Deploy Caro AlphaZero")
    print(f"Space: https://huggingface.co/spaces/{args.space}  (build Docker mất ~3-5 phút)")


if __name__ == "__main__":
    sys.exit(main())
