"""Tách vùng cây khỏi nền trước khi trích đặc trưng.

Ưu tiên SegFormer-b0, sau đó thử GrabCut nếu vùng cây quá nhỏ hoặc mô hình không khả dụng.
Lọc hình thái, chọn thành phần liên thông lớn gần tâm và lấp lỗ để tạo mặt nạ hình bao.
Dùng mặt nạ chữ nhật làm phương án cuối. Trả về tên phương án để thống kê.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

from . import segformer

# Tham số phân đoạn và phương án dự phòng GrabCut.
WORK_SIZE = 256          # Thu nhỏ ảnh trước khi chạy GrabCut để giảm chi phí xử lý.
GRABCUT_ITERS = 5
MIN_COVERAGE = 0.02      # Vùng cây dưới tỷ lệ này sẽ kích hoạt phương án tiếp theo.


# Mặt nạ dự phòng giữ vùng chữ nhật ở giữa ảnh.
def _default_mask(h: int, w: int) -> np.ndarray:
    m = np.zeros((h, w), bool)
    m[int(h * 0.08):int(h * 0.92), int(w * 0.2):int(w * 0.8)] = True
    return m


# Đoán vùng trời sáng ít bão hòa hoặc xanh lam dựa trên HSV.
# Giá trị sắc độ theo thang của OpenCV. Dùng điều kiện này để bỏ điểm ảnh trời khỏi vùng cây.
def _sky(small: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    hh, ss, vv = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    sky_white = (ss < 40) & (vv > 170)
    sky_blue = (hh > 90) & (hh < 130) & (ss > 40) & (vv > 120)
    return sky_white | sky_blue


# Khởi tạo GrabCut bằng hình chữ nhật, ước lượng mô hình màu và cắt đồ thị qua các vòng lặp.
# Gộp các điểm được nhận là cây chắc chắn hoặc có khả năng là cây.
def _grabcut(bgr: np.ndarray, mask: np.ndarray, rect, mode: int) -> np.ndarray:
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(bgr, mask, rect, bgd, fgd, GRABCUT_ITERS, mode)
    except cv2.error:
        return np.zeros(mask.shape, np.uint8)
    return np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)


# Làm sạch mặt nạ thô để giữ vùng cây chính.
# Bỏ vùng trời, dùng phép đóng để nối các mảnh và phép mở để bỏ nhiễu nhỏ.
# Chấm điểm mỗi thành phần theo diện tích và khoảng cách tới tâm ảnh.
# Ưu tiên vùng vừa lớn vừa gần tâm để giảm ảnh hưởng của cây hậu cảnh.
# Lấp lỗ bên trong thành phần đã chọn để có mặt nạ hình bao.
def _clean(fg: np.ndarray, sky: np.ndarray) -> np.ndarray:
    fg = fg.copy()
    fg[sky] = 0
    sh, sw = fg.shape
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k, iterations=2)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k, iterations=1)

    n, lab, stats, cent = cv2.connectedComponentsWithStats(fg, 8)
    if n > 1:
        cx, cy = sw / 2, sh / 2
        best, best_score = 0, -1.0
        for i in range(1, n):
            area = stats[i, cv2.CC_STAT_AREA]
            d = np.hypot(cent[i][0] - cx, cent[i][1] - cy) / max(sw, sh)
            score = area * (1 - 0.8 * d)
            if score > best_score:
                best, best_score = i, score
        fg = (lab == best).astype(np.uint8)
    return ndimage.binary_fill_holes(fg.astype(bool))


def foreground_mask(rgb: np.ndarray, return_method: bool = False):
    # Thử SegFormer, GrabCut rồi mặt nạ chữ nhật nếu cần.
    # Làm sạch ở kích thước làm việc trước khi đưa mặt nạ về kích thước đầu vào.
    """Trả về mặt nạ bool có cùng chiều cao và chiều rộng với ảnh.
    Nếu return_method được bật, trả thêm tên phương án phân đoạn.
    """
    h, w = rgb.shape[:2]
    scale = WORK_SIZE / max(h, w)
    small = cv2.resize(rgb, (max(8, int(w * scale)), max(8, int(h * scale))), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    bgr = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
    sky = _sky(small)
    rect = (int(sw * 0.08), int(sh * 0.04), int(sw * 0.84), int(sh * 0.92))

    fg, method = None, ""
    if segformer.is_available():
        tree = cv2.resize(segformer.tree_mask(rgb).astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST)
        fg, method = _clean(tree, np.zeros_like(sky)), "segformer"   # Kết quả SegFormer đã phân lớp vùng trời.
    # Thử GrabCut nếu SegFormer không khả dụng hoặc mặt nạ quá nhỏ.
    if fg is None or fg.mean() < MIN_COVERAGE:
        fg = _clean(_grabcut(bgr, np.zeros((sh, sw), np.uint8), rect, cv2.GC_INIT_WITH_RECT), sky)
        method = "grabcut"
    if fg.mean() < MIN_COVERAGE:
        mask, method = _default_mask(h, w), "default_rect"
    else:
        mask = cv2.resize(fg.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    return (mask, method) if return_method else mask


# Tham số ghép vùng cây lên nền trắng.
CUTOUT_MARGIN = 9        # Giới hạn vùng điểm ảnh cây được giữ quanh mặt nạ hình bao, tính bằng pixel.
FEATHER_SIGMA = 1.0      # Độ lệch chuẩn Gaussian tính bằng pixel để làm mềm viền.
BACKGROUND = 255         # Mức màu trắng dùng làm nền.


def remove_background(rgb: np.ndarray):
    """Trả về ảnh nền trắng, mặt nạ hình bao, mặt nạ điểm ảnh cây và phương án phân đoạn.

    Hình dạng dùng mặt nạ đã lấp lỗ. Ảnh ghép giữ chi tiết từ mặt nạ điểm ảnh và bỏ các khe trời giữa cành.
    """
    # Dùng mặt nạ hình bao đã lấp lỗ cho đặc trưng hình dạng.
    # Dùng mặt nạ chi tiết để giữ khe nền giữa cành khi ghép ảnh.
    mask, method = foreground_mask(rgb, return_method=True)
    cut = mask
    if method == "segformer":
        # Giữ điểm ảnh cây trong vùng giãn quanh hình bao và loại điểm ảnh nghi là trời.
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * CUTOUT_MARGIN + 1,) * 2)
        near = cv2.dilate(mask.astype(np.uint8), k).astype(bool)
        cut = segformer.tree_mask(rgb, full_res=True) & near & ~_sky(rgb)   # Bỏ các điểm ảnh trời còn lọt giữa cành.
    # Làm mượt alpha bằng lọc Gaussian rồi ghép cây lên nền trắng.
    alpha = cv2.GaussianBlur(cut.astype(np.float32), (0, 0), FEATHER_SIGMA)[..., None]
    clean = rgb.astype(np.float32) * alpha + BACKGROUND * (1 - alpha)
    return clean.round().astype(np.uint8), mask, cut, method


# Tìm khung bao dùng khi tính lưới màu, lưới hình dạng và biên dạng bề rộng.
# Các lưới đo vị trí tương đối theo khung bao cây.
def mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    """Trả về biên trên, trái, dưới, phải. Hai biên cuối không thuộc lát cắt."""
    ys, xs = np.where(mask)
    if len(ys) == 0:
        h, w = mask.shape
        return 0, 0, h, w
    return int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1


# Phủ màu bán trong suốt lên vùng mặt nạ để minh họa.
def overlay(rgb: np.ndarray, mask: np.ndarray, color=(255, 40, 40), alpha=0.45) -> np.ndarray:
    out = rgb.astype(np.float32).copy()
    out[mask] = out[mask] * (1 - alpha) + np.array(color, np.float32) * alpha
    return out.astype(np.uint8)
