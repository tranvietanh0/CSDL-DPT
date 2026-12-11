"""Trích 369 chiều mô tả màu sắc vùng cây.

hsv_fg gồm 72 ô HSV của các điểm ảnh trong mặt nạ.
hsv_grid gồm 144 ô, chia khung bao thành 9 vùng để giữ thông tin vị trí màu.
hsv_cum gồm 72 tổng lũy tích của hsv_fg, chia cho số ô.
pwh gồm 72 ô có trọng số dựa trên khoảng cách CIE Lab.
moments gồm trung bình, độ lệch chuẩn và độ lệch của ba kênh HSV.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..segment import mask_bbox

# Lượng tử hóa sắc độ thành 8 mức, độ bão hòa và độ sáng mỗi kênh thành 3 mức.
# Chia sắc độ mịn hơn để phân biệt các dải màu tán.
HSV_BINS = (8, 3, 3)
# Mỗi vùng của lưới 3 × 3 có biểu đồ HSV gồm 16 ô.
GRID = 3
GRID_BINS = (4, 2, 2)
# Các cận trên loại trừ của OpenCV là 180 cho H và 256 cho S, V.
HSV_RANGES = [0, 180, 0, 256, 0, 256]
PWH_NEAREST = 4          # Số màu đại diện nhận trọng số từ mỗi điểm ảnh.
PWH_MAX_PIXELS = 6000    # Giới hạn số điểm lấy mẫu đều để tính PWH.


def _bin_centers_lab() -> np.ndarray:
    """Đổi tâm 72 ô HSV sang CIE Lab theo thứ tự của calcHist()."""
    h = (np.arange(HSV_BINS[0]) + 0.5) * 180 / HSV_BINS[0]
    sv = [(np.arange(n) + 0.5) * 256 / n for n in HSV_BINS[1:]]
    grid = np.array([[a, b, c] for a in h for b in sv[0] for c in sv[1]], np.float32)
    rgb = cv2.cvtColor(grid.astype(np.uint8)[None], cv2.COLOR_HSV2RGB)
    return cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)[0]


CENTERS_LAB = _bin_centers_lab()


# Đổi ảnh RGB sang HSV bằng OpenCV.
def to_hsv(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)


# Đếm số điểm ảnh thuộc từng ô HSV và chia cho tổng nếu biểu đồ có mẫu.
# Dùng tỷ lệ để biểu đồ ít phụ thuộc vào số điểm ảnh.
def hsv_hist(hsv: np.ndarray, mask: np.ndarray | None = None, bins=HSV_BINS) -> np.ndarray:
    m = None if mask is None else mask.astype(np.uint8)
    h = cv2.calcHist([hsv], [0, 1, 2], m, list(bins), HSV_RANGES).flatten().astype(np.float32)
    s = h.sum()
    return h / s if s > 0 else h


def grid_hist(hsv: np.ndarray, mask: np.ndarray, grid: int = GRID, bins=GRID_BINS) -> np.ndarray:
    """Chia khung bao cây thành 9 vùng. Vùng không có điểm ảnh cây cho vector bằng 0."""
    t, l, b, r = mask_bbox(mask)
    # Cắt theo khung bao để các vùng diễn tả vị trí tương đối trên cây.
    hsv, mask = hsv[t:b, l:r], mask[t:b, l:r]
    H, W = hsv.shape[:2]
    out = []
    for i in range(grid):
        for j in range(grid):
            ys, xs = slice(i * H // grid, (i + 1) * H // grid), slice(j * W // grid, (j + 1) * W // grid)
            out.append(hsv_hist(np.ascontiguousarray(hsv[ys, xs]), mask[ys, xs], bins))
    return np.concatenate(out)


# Tính trung bình, độ lệch chuẩn và độ lệch của H, S, V.
# Đưa giá trị kênh về thang gần [0, 1] và giới hạn độ lệch bằng tanh.
def color_moments(hsv: np.ndarray, mask: np.ndarray) -> np.ndarray:
    px = hsv[mask].astype(np.float32) if mask.any() else hsv.reshape(-1, 3).astype(np.float32)
    px = px / np.array([180.0, 255.0, 255.0], np.float32)
    mean = px.mean(0)
    std = px.std(0)
    skew = ((px - mean) ** 3).mean(0) / (std ** 3 + 1e-6)
    return np.concatenate([mean, std, np.tanh(skew)]).astype(np.float32)


# Ô thứ i của biểu đồ lũy tích là tổng các ô từ 0 đến i.
# Chia kết quả cho số ô để đưa về thang phù hợp khi ghép với các khối khác.
def cumulative_hist(h: np.ndarray) -> np.ndarray:
    return (np.cumsum(h) / h.size).astype(np.float32)


def weighted_hist(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Phân bổ trọng số cho các màu đại diện gần nhất trong CIE Lab."""
    # Mỗi điểm chia trọng số cho bốn màu đại diện theo nghịch đảo của 1 cộng khoảng cách.
    # Dùng khoảng cách cảm nhận để giảm độ nhạy với dao động nhỏ của màu.
    # Lấy mẫu đều tối đa 6.000 điểm ảnh.
    px = rgb[mask] if mask.any() else rgb.reshape(-1, 3)
    if len(px) > PWH_MAX_PIXELS:
        px = px[np.linspace(0, len(px) - 1, PWH_MAX_PIXELS).astype(int)]
    lab = cv2.cvtColor(px.astype(np.float32)[None] / 255, cv2.COLOR_RGB2Lab)[0]
    d = np.sqrt(((lab[:, None, :] - CENTERS_LAB[None]) ** 2).sum(axis=2))
    near = np.argsort(d, axis=1)[:, :PWH_NEAREST]
    w = 1.0 / (np.take_along_axis(d, near, axis=1) + 1.0)
    w /= w.sum(axis=1, keepdims=True)
    out = np.bincount(near.ravel(), weights=w.ravel(), minlength=len(CENTERS_LAB)).astype(np.float32)
    return out / out.sum()


# Ghép năm khối thành vector màu 369 chiều và trả về bố cục các khối.
def extract(rgb: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, list[tuple[str, int]]]:
    hsv = to_hsv(rgb)
    fg = hsv_hist(hsv, mask)
    blocks = [
        ("hsv_fg", fg),
        ("hsv_grid", grid_hist(hsv, mask)),
        ("hsv_cum", cumulative_hist(fg)),
        ("pwh", weighted_hist(rgb, mask)),
        ("moments", color_moments(hsv, mask)),
    ]
    vec = np.concatenate([b for _, b in blocks]).astype(np.float32)
    layout = [(n, int(b.size)) for n, b in blocks]
    return vec, layout
