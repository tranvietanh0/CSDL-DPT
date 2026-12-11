"""Cung cấp giao diện chung để trích rút các bộ đặc trưng.

Mỗi bộ trả về vector float32 và danh sách các khối, gồm tên và số chiều.
Bốn bộ có tổng 1.847 chiều khi dùng MobileNetV2 GAP. Màu dùng L1, hình dạng và kết cấu dùng L2 sau z-score, embedding dùng khoảng cách cosine.
Cả bước dựng CSDL và truy vấn dùng các bộ trích rút này.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PIL import Image

from .. import config
from ..preprocess import normalize_image
from ..segment import foreground_mask
from . import color, shape, texture

# Phiên bản bộ trích rút được lưu trong feature_sets để theo dõi thay đổi.
EXTRACTOR_VERSION = "2.0.0"  # Phiên bản 2 tính đặc trưng từ ảnh đã tách nền.

# Khai báo mô-đun, độ đo và mô tả cho ba bộ thủ công.
SET_INFO = {
    "color": {"module": color, "metric": config.SET_METRIC["color"],
              "description": "Mau sac cua cay (anh da tach nen): bieu do HSV 8x3x3, theo luoi 3x3 tren hop bao, moment mau"},
    "shape": {"module": shape, "metric": config.SET_METRIC["shape"],
              "description": "Hinh dang tan cay: do do vung, moment Hu, luoi 8x8 (nguong 15%), Fourier, profile be rong"},
    "texture": {"module": texture, "metric": config.SET_METRIC["texture"],
                "description": "Ket cau / bo cuc: GLCM, LBP, bieu do huong canh, Tamura, he so DCT tan so thap"},
}


# Nạp MobileNetV2 khi có ONNX Runtime và mô hình phù hợp. Khi không nạp được, trả về None.
def _deep_module():
    try:
        from . import deep  # noqa: WPS433 - Nạp phụ thuộc tùy chọn khi cần.
        return deep if deep.is_available() else None
    except Exception:  # noqa: BLE001
        return None


# Liệt kê các bộ có thể trích rút trong môi trường hiện tại.
def available_sets(include_deep: bool = True) -> list[str]:
    sets = ["color", "shape", "texture"]
    if include_deep and _deep_module() is not None:
        sets.append("deep")
    return sets


def load_rgb(path: str | Path) -> np.ndarray:
    """Đọc ảnh rồi chuẩn hóa về kích thước cấu hình và không gian màu RGB."""
    img = Image.open(path)
    return np.asarray(normalize_image(img), dtype=np.uint8)


def extract_all(rgb: np.ndarray, mask: np.ndarray | None = None, sets: list[str] | None = None,
                with_timing: bool = False, pixel_mask: np.ndarray | None = None):
    """Trả về vector và bố cục khối của từng bộ được yêu cầu.

    mask là mặt nạ hình bao đã lấp lỗ, dùng cho bộ hình dạng.
    pixel_mask giữ các điểm ảnh cây, dùng cho bộ màu và kết cấu. Mặc định dùng mask.
    """
    # Tính mặt nạ vùng cây nếu bên gọi chưa cung cấp.
    if mask is None:
        mask = foreground_mask(rgb)
    if pixel_mask is None:
        pixel_mask = mask
    sets = sets or available_sets()
    out, timing = {}, {}
    for name in sets:
        t0 = time.perf_counter()
        if name == "deep":
            mod = _deep_module()
            if mod is None:
                continue
            out[name] = mod.extract(rgb, mask)
        else:
            # Hình dạng dùng mặt nạ hình bao. Bộ màu và kết cấu nhận mặt nạ điểm ảnh cây.
            out[name] = SET_INFO[name]["module"].extract(rgb, mask if name == "shape" else pixel_mask)
        timing[name] = (time.perf_counter() - t0) * 1000
    return (out, timing) if with_timing else out


# Trả về độ đo và mô tả của một bộ để lưu vào feature_sets.
def describe(set_name: str) -> dict:
    if set_name == "deep":
        return {"metric": config.SET_METRIC["deep"],
                "description": "Embedding sau MobileNetV2 (ImageNet) - dac trung ngu nghia bac cao"}
    return {"metric": SET_INFO[set_name]["metric"], "description": SET_INFO[set_name]["description"]}


# Chia vector thành các lát theo tên và số chiều trong layout.
# Dùng các lát để trình bày giá trị trung gian và phân tích đóng góp khoảng cách.
def split_blocks(vec: np.ndarray, layout: list[tuple[str, int]]) -> dict[str, np.ndarray]:
    out, i = {}, 0
    for name, d in layout:
        out[name] = vec[i:i + d]
        i += d
    return out
