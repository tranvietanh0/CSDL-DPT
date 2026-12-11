"""Trích embedding thị giác bằng MobileNetV2 đã huấn luyện trên ImageNet.

Mô hình ONNX ưu tiên đầu ra GlobalAveragePool 1.280 chiều. Khi không tạo được đầu ra này, dùng logits 1.000 chiều của mô hình gốc.
Hai phiên bản dùng cùng trọng số và được lưu trong config.MODEL_DIR.

Đổi kích thước ảnh về 224 × 224, áp dụng chuẩn hóa ImageNet và chạy ONNX Runtime.
Chuẩn hóa L2 từng vector để dùng khoảng cách cosine.
"""
from __future__ import annotations

import os
import subprocess
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from .. import config

MODEL_URL = ("https://github.com/onnx/models/raw/main/validated/vision/"
             "classification/mobilenet/model/mobilenetv2-12.onnx")
MODEL_NAME = "mobilenetv2-12.onnx"
FEAT_NAME = "mobilenetv2-12-feat.onnx"
MIN_MODEL_BYTES = 1 << 20  # Tệp dưới ngưỡng có thể tải dở hoặc bị hỏng.
DOWNLOAD_TIMEOUT = 120  # Thời gian chờ tải tính bằng giây.
DOWNLOAD_CHUNK = 1 << 20

INPUT_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)
EPS = 1e-12

GAP_OP = "GlobalAveragePool"

# Ánh xạ chế độ đầu ra tới tên khối và số chiều.
BLOCKS = {
    "gap": ("mobilenetv2_gap", 1280),
    "logits": ("mobilenetv2_logits", 1000),
}

_SESSION = None  # Khởi tạo InferenceSession khi dùng lần đầu.
_MODE = None  # Chế độ đầu ra là GAP hoặc logits.
_STATE = None  # None nghĩa là chưa thử nạp. True hoặc False là kết quả đã ghi nhớ.
_ERROR = ""  # Lý do nạp thất bại được dùng trong thông báo RuntimeError.


def ensure_model() -> Path:
    """Trả về đường dẫn mô hình chạy được trong config.MODEL_DIR.

    Tải mô hình gốc nếu cần và ưu tiên phiên bản xuất tensor GlobalAveragePool nếu tạo được.
    """
    src = _model_path()
    if not _is_complete(src):
        _download(src)
    feat = _feat_path()
    if _is_complete(feat):
        return feat
    return _build_feat(src) or src


def is_available() -> bool:
    """Trả về True nếu tạo được phiên suy luận. Lỗi nạp được chuyển thành False."""
    try:
        return _load() is not None
    except Exception:  # noqa: BLE001 - Hàm chuyển lỗi nạp thành trạng thái không khả dụng.
        return False


def preprocess(rgb: np.ndarray) -> np.ndarray:
    """Chuẩn hóa RGB uint8 thành tensor float32 NCHW kích thước 1 × 3 × 224 × 224 theo ImageNet."""
    img = cv2.resize(rgb, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
    x = img.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(x, (2, 0, 1))[None].astype(np.float32)


def extract_batch(rgbs: list[np.ndarray]) -> np.ndarray:
    """Chạy suy luận cho một lô ảnh và trả về ma trận float32 đã chuẩn hóa L2 từng hàng."""
    state = _load()
    if state is None:
        raise RuntimeError(_unavailable_message())
    sess, mode = state
    dim = BLOCKS[mode][1]
    if not rgbs:
        return np.zeros((0, dim), np.float32)
    # Ghép tensor đã chuẩn bị thành một lô ảnh.
    x = np.concatenate([preprocess(rgb) for rgb in rgbs], axis=0)
    if _batch_is_fixed_one(sess):
        # Chạy tuần tự rồi ghép kết quả nếu mô hình chỉ nhận lô một ảnh.
        y = np.concatenate([_run(sess, x[i:i + 1]) for i in range(x.shape[0])], axis=0)
    else:
        y = _run(sess, x)
    y = y.reshape(y.shape[0], -1).astype(np.float32)  # Bỏ hai trục kích thước 1 của đầu ra GAP.
    # Đưa độ dài mỗi vector về 1 để so sánh theo hướng.
    # Dùng giá trị nhỏ nhất EPS để tránh chia cho 0.
    norms = np.linalg.norm(y, axis=1, keepdims=True)
    return (y / np.maximum(norms, EPS)).astype(np.float32)


def extract(rgb: np.ndarray, mask: np.ndarray | None = None) -> tuple[np.ndarray, list[tuple[str, int]]]:
    """Trả về vector embedding của một ảnh và bố cục khối.

    Hàm nhận mask để dùng chung giao diện với các bộ khác. Mạng nhận toàn bộ ảnh RGB được truyền vào.
    """
    state = _load()
    if state is None:
        raise RuntimeError(_unavailable_message())
    block, dim = BLOCKS[state[1]]
    vec = extract_batch([rgb])[0]
    return vec.astype(np.float32), [(block, dim)]


# Đường dẫn và tải mô hình.

def _model_path() -> Path:
    return Path(config.MODEL_DIR) / MODEL_NAME


def _feat_path() -> Path:
    return Path(config.MODEL_DIR) / FEAT_NAME


def _is_complete(path: Path) -> bool:
    """Kiểm tra tệp có tồn tại và lớn hơn ngưỡng tối thiểu."""
    try:
        return path.is_file() and path.stat().st_size > MIN_MODEL_BYTES
    except OSError:
        return False


def _download(dest: Path) -> None:
    """Tải theo khối vào tệp tạm rồi thay thế đích sau khi kiểm tra."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(MODEL_URL, headers={"User-Agent": config.USER_AGENT})
    print(f"[deep] dang tai model: {MODEL_URL}", flush=True)
    try:
        with urllib.request.urlopen(req, timeout=DOWNLOAD_TIMEOUT) as resp, open(tmp, "wb") as fh:
            while True:
                chunk = resp.read(DOWNLOAD_CHUNK)
                if not chunk:
                    break
                fh.write(chunk)
        if not _is_complete(tmp):
            raise OSError(f"file tai ve qua nho: {tmp} ({tmp.stat().st_size} bytes)")
        os.replace(tmp, dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    print(f"[deep] da tai {dest} ({dest.stat().st_size} bytes)", flush=True)


# Tạo phiên bản mô hình xuất tensor GAP.

def _build_feat(src: Path) -> Path | None:
    """Đặt tensor GlobalAveragePool làm đầu ra và lưu bản ONNX đặc trưng.

    Giữ nguyên các trọng số. Trả về None nếu không có công cụ hoặc không tạo được bản mới.
    """
    feat = _feat_path()
    try:
        import onnx  # noqa: WPS433 - Chỉ cần ONNX khi tạo phiên bản xuất GAP.
    except ImportError:
        if _pip_install_onnx():
            try:
                import onnx  # noqa: WPS433
            except ImportError:
                print("[deep] khong import duoc goi onnx -> dung logits 1000 chieu", flush=True)
                return None
        else:
            print("[deep] thieu goi onnx -> dung logits 1000 chieu", flush=True)
            return None
    try:
        model = onnx.load(str(src))
        out_name = _add_gap_output(model.graph)
        if out_name is None:
            return None
        model.graph.output.append(_gap_value_info(onnx, model, out_name))
        onnx.checker.check_model(model)
        feat.parent.mkdir(parents=True, exist_ok=True)
        onnx.save(model, str(feat))
    except Exception as exc:  # noqa: BLE001 - Dùng đầu ra logits khi tạo bản đặc trưng thất bại.
        print(f"[deep] khong tao duoc model feat ({exc}) -> dung logits 1000 chieu", flush=True)
        return None
    print(f"[deep] da tao model feat: {feat} (dau ra {out_name} = lop GAP)", flush=True)
    return feat


def _add_gap_output(graph) -> str | None:
    """Chuyển đầu ra đồ thị sang tensor GlobalAveragePool. Trả về None nếu không tìm thấy lớp."""
    for node in graph.node:
        if node.op_type != GAP_OP:
            continue
        if len(node.output) >= 1 and node.output[0]:
            del graph.output[:]  # Bỏ đầu ra logits cũ để chỉ giữ tensor GAP.
            return node.output[0]
    print(f"[deep] model khong co node {GAP_OP}", flush=True)
    return None


def _gap_value_info(onnx, model, out_name: str):
    """Tạo ValueInfo kiểu float cho tensor GAP và suy ra kích thước nếu có thể."""
    try:
        inferred = onnx.shape_inference.infer_shapes(model)
        for value in list(inferred.graph.value_info) + list(inferred.graph.output):
            if value.name == out_name and value.type.HasField("tensor_type"):
                info = onnx.ValueInfoProto()
                info.CopyFrom(value)
                info.type.ClearField("denotation")
                return info
    except Exception:  # noqa: BLE001 - Dùng kích thước dự phòng nếu phép suy luận thất bại.
        pass
    dims = [1, BLOCKS["gap"][1]]
    return onnx.helper.make_tensor_value_info(out_name, onnx.TensorProto.FLOAT, dims)


def _pip_install_onnx() -> bool:
    """Thử cài onnx bằng pip của trình Python hiện tại và trả về trạng thái thành công."""
    try:
        proc = subprocess.run([sys.executable, "-m", "pip", "install", "onnx"],
                              capture_output=True, text=True, timeout=600)
    except Exception as exc:  # noqa: BLE001
        print(f"[deep] khong chay duoc pip install onnx ({exc})", flush=True)
        return False
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-1:] or [""]
        print(f"[deep] pip install onnx that bai: {tail[0]}", flush=True)
        return False
    print("[deep] da cai goi onnx", flush=True)
    return True


# Phiên suy luận được tạo khi cần và dùng lại.

def _load():
    """Nạp và lưu phiên suy luận cùng chế độ đầu ra. Trả về None nếu không khả dụng."""
    global _SESSION, _MODE, _STATE, _ERROR  # noqa: PLW0603 - Ghi nhớ phiên suy luận ở phạm vi mô-đun.
    if _STATE is not None:
        return (_SESSION, _MODE) if _STATE else None
    try:
        import onnxruntime as ort  # noqa: WPS433

        path = ensure_model()
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        output = sess.get_outputs()[0]
        dim = _output_dim(output.shape)
        if dim == BLOCKS["gap"][1]:
            _MODE = "gap"
        elif dim == BLOCKS["logits"][1]:
            _MODE = "logits"
        else:
            _STATE, _ERROR = False, f"so chieu dau ra khong ho tro: {dim} ({output.name})"
            return None
        _SESSION, _STATE, _ERROR = sess, True, ""
        print(f"[deep] san sang: {path.name} -> {output.name} ({_MODE}, {dim} chieu)", flush=True)
        return sess, _MODE
    except Exception as exc:  # noqa: BLE001 - Ghi lại lỗi để mã gọi có thể bỏ qua bộ embedding.
        _STATE, _SESSION, _ERROR = False, None, f"{type(exc).__name__}: {exc}"
        return None


def _output_dim(shape) -> int:
    """Đọc số chiều đặc trưng từ đầu ra logits hoặc từ trục kênh của GAP."""
    dims = [d for d in (shape or []) if isinstance(d, int) and d > 1]
    return int(dims[-1]) if dims else 0


# Chạy ONNX Runtime và lấy tensor đầu ra đầu tiên.
def _run(sess, x: np.ndarray) -> np.ndarray:
    name = sess.get_inputs()[0].name
    return np.asarray(sess.run(None, {name: x})[0])


def _batch_is_fixed_one(sess) -> bool:
    """Kiểm tra mô hình có cố định kích thước lô bằng 1 hay không."""
    shape = sess.get_inputs()[0].shape
    if not shape:
        return False
    dim = shape[0]
    return isinstance(dim, int) and dim == 1


def _unavailable_message() -> str:
    return ("Bo dac trung 'deep' chua san sang (thieu onnxruntime hoac khong tai duoc model "
            f"MobileNetV2 vao {config.MODEL_DIR}). Ly do: {_ERROR or 'chua ro'}. "
            "He thong van chay duoc voi color/shape/texture.")
