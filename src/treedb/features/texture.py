"""Trích 85 chiều mô tả kết cấu và bố cục từ ảnh xám của cây.

glcm gồm 10 thống kê đồng xuất hiện mức xám. lbp gồm 28 ô biểu đồ mẫu nhị phân cục bộ.
edge gồm 8 hướng gradient và mật độ cạnh. tamura gồm độ thô, tương phản và tính định hướng.
dct giữ 35 hệ số tần số thấp từ ảnh xám thu nhỏ, bỏ hệ số DC.
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

from ..segment import mask_bbox

# Lượng tử hóa còn 32 mức xám và xét cặp điểm ảnh ở khoảng cách 1, 3 theo bốn hướng.
GLCM_LEVELS = 32
GLCM_DISTANCES = (1, 3)
GLCM_ANGLES = (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
GLCM_PROPS = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation")
# Dùng 8 hướng cạnh và khối DCT 6 × 6 trên ảnh xám thu nhỏ 64 × 64.
EDGE_BINS = 8
DCT_SIZE = 64
DCT_BLOCK = 6


# Chuyển RGB sang ảnh xám để tính kết cấu.
def to_gray(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


# Cắt ảnh xám và mặt nạ theo khung bao cây.
def _crop(gray: np.ndarray, mask: np.ndarray):
    t, l, b, r = mask_bbox(mask)
    return gray[t:b, l:r], mask[t:b, l:r]


# GLCM đếm tần suất đồng xuất hiện của cặp mức xám theo khoảng cách và hướng.
# Năm thuộc tính ở hai khoảng cách tạo thành 10 chiều.
# Contrast và dissimilarity đo chênh lệch mức xám giữa các điểm lân cận.
# Homogeneity và energy phản ánh mức đồng đều của các cặp mức xám.
# Correlation đo tương quan tuyến tính của mức xám lân cận.
# Chia contrast và dissimilarity cho giá trị cực đại lý thuyết.
def glcm_features(gray_crop: np.ndarray) -> np.ndarray:
    q = (gray_crop.astype(np.int32) * GLCM_LEVELS // 256).astype(np.uint8)
    if q.shape[0] < 4 or q.shape[1] < 4:
        return np.zeros(len(GLCM_PROPS) * len(GLCM_DISTANCES), np.float32)
    g = graycomatrix(q, distances=list(GLCM_DISTANCES), angles=list(GLCM_ANGLES), levels=GLCM_LEVELS,
                     symmetric=True, normed=True)
    out = []
    for prop in GLCM_PROPS:
        v = graycoprops(g, prop).mean(axis=1)        # Lấy trung bình qua bốn hướng để giảm độ nhạy với hướng ảnh.
        if prop == "contrast":
            v = v / (GLCM_LEVELS - 1) ** 2
        elif prop == "dissimilarity":
            v = v / (GLCM_LEVELS - 1)
        out.append(v)
    return np.concatenate(out).astype(np.float32)


# LBP so sánh một điểm ảnh với P điểm lân cận trên vòng bán kính R.
# Dùng biến thể uniform để tạo biểu đồ P + 2 ô.
# Ghép hai thang gồm 10 ô ở bán kính 1 và 18 ô ở bán kính 2.
def lbp_hist(gray_crop: np.ndarray, mask_crop: np.ndarray) -> np.ndarray:
    out = []
    for P, R in ((8, 1), (16, 2)):
        lbp = local_binary_pattern(gray_crop, P, R, method="uniform")
        vals = lbp[mask_crop] if mask_crop.any() else lbp.flatten()
        h, _ = np.histogram(vals, bins=P + 2, range=(0, P + 2))
        h = h.astype(np.float32)
        out.append(h / max(h.sum(), 1))
    return np.concatenate(out)


# Tính gradient Sobel rồi cộng độ lớn gradient theo 8 khoảng hướng.
# Thêm mật độ điểm ảnh có gradient vượt ngưỡng cạnh mạnh.
def edge_hist(gray_crop: np.ndarray, mask_crop: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(gray_crop, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_crop, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ang = (np.arctan2(gy, gx) + np.pi) % np.pi           # Quy hướng gradient không dấu về khoảng từ 0 đến π.
    sel = mask_crop if mask_crop.any() else np.ones_like(mask_crop, bool)
    h, _ = np.histogram(ang[sel], bins=EDGE_BINS, range=(0, np.pi), weights=mag[sel])
    h = h.astype(np.float32)
    h = h / max(h.sum(), 1e-6)
    density = float((mag[sel] > 60).mean()) if sel.any() else 0.0
    return np.concatenate([h, [density]]).astype(np.float32)


# Tính ba thuộc tính Tamura trên vùng cây.
# Độ thô đo kích thước điển hình của các thành phần kết cấu.
# Độ tương phản dùng độ lệch chuẩn và hiệu chỉnh theo độ nhọn.
# Tính định hướng cao khi các cạnh tập trung ở ít hướng.
def tamura(gray_crop: np.ndarray, mask_crop: np.ndarray) -> np.ndarray:
    g = gray_crop.astype(np.float32)
    sel = mask_crop if mask_crop.any() else np.ones_like(mask_crop, bool)
    # Chọn kích thước cửa sổ cho chênh lệch trung bình lớn nhất ở mỗi điểm ảnh.
    best = np.zeros_like(g)
    best_k = np.ones_like(g)
    for k in range(1, 6):
        s = 2 ** k
        if s * 2 >= min(g.shape):
            break
        avg = cv2.blur(g, (s, s))
        dh = np.abs(np.roll(avg, s, axis=1) - np.roll(avg, -s, axis=1))
        dv = np.abs(np.roll(avg, s, axis=0) - np.roll(avg, -s, axis=0))
        e = np.maximum(dh, dv)
        upd = e > best
        best[upd] = e[upd]
        best_k[upd] = s
    coarseness = float(np.log2(best_k[sel]).mean() / 5.0)
    # Tính độ tương phản từ độ lệch chuẩn và căn bậc bốn của độ nhọn.
    px = g[sel]
    mu, sd = px.mean(), px.std()
    kurt = ((px - mu) ** 4).mean() / (sd ** 4 + 1e-6) if sd > 0 else 0.0
    contrast = float(sd / (kurt ** 0.25 + 1e-6) / 128.0) if kurt > 0 else 0.0
    # Tính độ tập trung của biểu đồ hướng bằng 1 trừ entropy chuẩn hóa.
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)[sel]
    ang = ((np.arctan2(gy, gx) + np.pi) % np.pi)[sel]
    strong = mag > 30
    if strong.sum() > 10:
        h, _ = np.histogram(ang[strong], bins=16, range=(0, np.pi))
        p = h / h.sum()
        ent = -(p[p > 0] * np.log(p[p > 0])).sum() / np.log(16)
        directionality = float(1 - ent)
    else:
        directionality = 0.0
    return np.array([coarseness, contrast, directionality], np.float32)


# Lấy hệ số DCT tần số thấp trên toàn ảnh xám thu nhỏ để giữ bố cục sáng tối.
# Bỏ hệ số DC và chia hằng số để chuẩn hóa thang giá trị.
def dct_features(gray: np.ndarray) -> np.ndarray:
    g = cv2.resize(gray, (DCT_SIZE, DCT_SIZE), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(g)
    blk = d[:DCT_BLOCK, :DCT_BLOCK].flatten()[1:]        # Bỏ hệ số DC đại diện mức sáng trung bình.
    return (blk / (255.0 * DCT_SIZE / 4)).astype(np.float32)


# Ghép năm khối thành vector kết cấu 85 chiều và trả về bố cục.
# GLCM, LBP, cạnh và Tamura dùng vùng khung bao. DCT dùng toàn ảnh.
def extract(rgb: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, list[tuple[str, int]]]:
    gray = to_gray(rgb)
    gc, mc = _crop(gray, mask)
    blocks = [
        ("glcm", glcm_features(gc)),
        ("lbp", lbp_hist(gc, mc)),
        ("edge", edge_hist(gc, mc)),
        ("tamura", tamura(gc, mc)),
        ("dct", dct_features(gray)),
    ]
    vec = np.concatenate([b for _, b in blocks]).astype(np.float32)
    layout = [(n, int(b.size)) for n, b in blocks]
    return vec, layout
