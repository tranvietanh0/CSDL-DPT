"""Phân đoạn lớp cây bằng SegFormer-b0 đã tinh chỉnh trên ADE20K.

Mô hình ONNX tải từ Hugging Face, lưu trong config.MODEL_DIR và chạy bằng ONNX Runtime trên CPU.
Điểm ảnh được giữ khi logit lớp cây vượt logit của các lớp khác.
GrabCut được dùng ở segment.py khi mô hình không khả dụng hoặc vùng cây tìm được quá nhỏ.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np

from . import config

# Bản ONNX của SegFormer-b0 đã tinh chỉnh trên ảnh ADE20K kích thước 512 × 512.
MODEL_URL = "https://huggingface.co/Xenova/segformer-b0-finetuned-ade-512-512/resolve/main/onnx/model.onnx"
MODEL_NAME = "segformer-b0-ade.onnx"
# Tệp dưới ngưỡng dung lượng được tải lại.
MIN_MODEL_BYTES = 1 << 20
INPUT_SIZE = 512
# Chỉ số của lớp cây trong 150 lớp ADE20K.
TREE_CLASS = 4
# Mean và std dùng để chuẩn hóa ba kênh RGB theo ImageNet.
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

# Dùng lại phiên ONNX Runtime và lưu thông tin lỗi nếu không nạp được.
_SESSION = None
_ERROR: str | None = None


def _model_path() -> Path:
    return Path(config.MODEL_DIR) / MODEL_NAME


# Nạp mô hình, tải vào thư mục mô hình nếu cần. Ghi nguyên nhân nếu nạp thất bại.
def _load():
    global _SESSION, _ERROR
    if _SESSION is not None or _ERROR is not None:
        return _SESSION
    path = _model_path()
    try:
        if not (path.is_file() and path.stat().st_size > MIN_MODEL_BYTES):
            path.parent.mkdir(parents=True, exist_ok=True)
            req = urllib.request.Request(MODEL_URL, headers={"User-Agent": config.USER_AGENT})
            print(f"[segformer] dang tai model: {MODEL_URL}", flush=True)
            with urllib.request.urlopen(req, timeout=300) as r:
                path.write_bytes(r.read())
        import onnxruntime as ort
        _SESSION = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    except Exception as e:  # noqa: BLE001 - Trả về trạng thái không khả dụng để tầng phân đoạn dùng GrabCut.
        _ERROR = f"{type(e).__name__}: {e}"
        print(f"[segformer] khong kha dung, dung GrabCut. Ly do: {_ERROR}", flush=True)
    return _SESSION


def is_available() -> bool:
    return _load() is not None


def tree_mask(rgb: np.ndarray, full_res: bool = False) -> np.ndarray:
    """Trả về mặt nạ lớp cây từ ảnh RGB uint8.

    Mặc định dùng độ phân giải đầu ra của mô hình. Khi full_res được bật, nội suy độ chênh logit lên kích thước ảnh rồi lấy ngưỡng 0.
    Chỉ nội suy một bản đồ chênh lệch để giảm bộ nhớ.
    """
    import cv2
    sess = _load()
    # Đổi kích thước về 512 × 512, chuẩn hóa theo mean/std rồi chuyển tensor sang dạng NCHW.
    x = cv2.resize(rgb, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    x = ((x - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
    # Chạy mô hình để lấy tensor logit theo lớp ở độ phân giải 128 × 128.
    logits = sess.run(None, {sess.get_inputs()[0].name: x})[0][0]
    # Giữ lớp cây khi logit cây lớn hơn logit cao nhất của các lớp còn lại.
    margin = logits[TREE_CLASS] - np.delete(logits, TREE_CLASS, axis=0).max(0)
    if full_res:
        h, w = rgb.shape[:2]
        margin = cv2.resize(margin, (w, h), interpolation=cv2.INTER_LINEAR)
    return margin > 0
