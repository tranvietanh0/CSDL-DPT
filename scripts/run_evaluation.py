"""Chạy đánh giá bỏ-một và trên ảnh giữ riêng bằng python scripts/run_evaluation.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from treedb import evaluate  # noqa: E402

if __name__ == "__main__":
    evaluate.run()
