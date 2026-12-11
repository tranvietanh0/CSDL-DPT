"""Trích 113 chiều mô tả hình dạng cây từ mặt nạ hình bao.

region gồm 10 số đo vùng. hu gồm 7 moment Hu qua biến đổi logarit.
grid là lưới nhị phân 8 × 8. fourier giữ 16 biên độ đã chuẩn hóa của đường bao ngoài.
profile mô tả bề rộng theo 16 dải ngang từ ngọn xuống gốc.
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.measure import regionprops

from ..segment import mask_bbox

# Chọn kích thước lưới, ngưỡng diện tích, số hệ số và số điểm lấy mẫu đường bao.
GRID_N = 8
GRID_THRESHOLD = 0.15
FOURIER_N = 16
PROFILE_BANDS = 16
CONTOUR_SAMPLES = 128


# Đo 10 thuộc tính hình học của vùng trong mặt nạ.
# Tỷ lệ cao/rộng lớn hơn 1 biểu thị khung bao cao hơn chiều rộng.
# Solidity là tỷ lệ diện tích cây trên bao lồi, gần 1 khi vùng lấp đầy bao lồi.
def region_measures(mask: np.ndarray) -> np.ndarray:
    H, W = mask.shape
    props = regionprops(mask.astype(np.uint8))
    if not props:
        return np.zeros(10, np.float32)
    p = max(props, key=lambda r: r.area)
    top, left, bottom, right = p.bbox
    bh, bw = bottom - top, right - left
    cy, cx = p.centroid
    major = p.axis_major_length / max(H, W)
    minor = p.axis_minor_length / max(H, W)
    return np.array([
        p.area / (H * W),                    # Diện tích tương đối so với toàn ảnh.
        bh / max(bw, 1),                     # Tỷ lệ chiều cao trên chiều rộng của khung bao.
        p.extent,                            # Tỷ lệ diện tích vùng trên diện tích khung bao.
        p.solidity,                          # Tỷ lệ diện tích vùng trên diện tích bao lồi.
        p.eccentricity,                      # Độ lệch tâm của elip tương đương.
        major, minor,                        # Độ dài trục chính và trục phụ đã chuẩn hóa.
        abs(p.orientation) / (np.pi / 2),    # Hướng trục chính đã chuẩn hóa, với 0 là dọc và 1 là ngang.
        cx / W - 0.5, cy / H - 0.5,          # Độ lệch tâm vùng so với tâm ảnh.
    ], np.float32)


# Moment Hu mô tả hình dạng với tính bất biến lý thuyết theo tịnh tiến, tỷ lệ và xoay.
# Dùng logarit có dấu để đưa các giá trị rất nhỏ về thang dễ so sánh hơn.
def hu_moments(mask: np.ndarray) -> np.ndarray:
    m = cv2.moments(mask.astype(np.uint8), binaryImage=True)
    hu = cv2.HuMoments(m).flatten()
    return (-np.sign(hu) * np.log10(np.abs(hu) + 1e-12)).astype(np.float32)


# Co mặt nạ trong khung bao về lưới 8 × 8 để đo tỷ lệ diện tích cây mỗi ô.
# Gán 1 cho ô có tỷ lệ cây trên 15%.
def grid_descriptor(mask: np.ndarray, n: int = GRID_N, thr: float = GRID_THRESHOLD) -> np.ndarray:
    top, left, bottom, right = mask_bbox(mask)
    crop = mask[top:bottom, left:right].astype(np.float32)
    cover = cv2.resize(crop, (n, n), interpolation=cv2.INTER_AREA)  # Nội suy theo diện tích để xấp xỉ tỷ lệ cây trong mỗi ô.
    return (cover > thr).astype(np.float32).flatten()


# Lấy mẫu 128 điểm trên đường bao ngoài, đổi tọa độ thành số phức và tính FFT.
# Bỏ F0 để loại thành phần vị trí, chia cho biên độ F1 để chuẩn hóa kích thước.
# Giữ biên độ để giảm ảnh hưởng của pha, góc xoay và điểm bắt đầu.
def fourier_descriptor(mask: np.ndarray, n: int = FOURIER_N) -> np.ndarray:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.zeros(n, np.float32)
    c = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
    if len(c) < 8:
        return np.zeros(n, np.float32)
    idx = np.linspace(0, len(c) - 1, CONTOUR_SAMPLES).astype(int)
    z = c[idx, 0] + 1j * c[idx, 1]
    F = np.fft.fft(z)
    mag = np.abs(F)
    if mag[1] < 1e-6:
        return np.zeros(n, np.float32)
    desc = mag[2:2 + n] / mag[1]          # Bỏ thành phần DC, chuẩn hóa theo F1 và giữ các biên độ kế tiếp.
    return desc.astype(np.float32)


# Chia khung bao từ ngọn xuống gốc thành 16 dải và đo tỷ lệ cột có cây ở mỗi dải.
# Các dải phần tán thường rộng hơn khi xuống đến phần thân.
def width_profile(mask: np.ndarray, bands: int = PROFILE_BANDS) -> np.ndarray:
    top, left, bottom, right = mask_bbox(mask)
    crop = mask[top:bottom, left:right]
    bh = crop.shape[0]
    out = np.zeros(bands, np.float32)
    for i in range(bands):
        band = crop[i * bh // bands:max((i + 1) * bh // bands, i * bh // bands + 1)]
        out[i] = band.any(axis=0).mean() if band.size else 0.0  # Tỷ lệ bề rộng bị vùng cây chiếm trong dải.
    return out


# Ghép năm khối hình dạng thành 113 chiều. Tham số rgb giữ cho giao diện thống nhất.
def extract(rgb: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, list[tuple[str, int]]]:
    blocks = [
        ("region", region_measures(mask)),
        ("hu", hu_moments(mask)),
        ("grid", grid_descriptor(mask)),
        ("fourier", fourier_descriptor(mask)),
        ("profile", width_profile(mask)),
    ]
    vec = np.concatenate([b for _, b in blocks]).astype(np.float32)
    layout = [(n, int(b.size)) for n, b in blocks]
    return vec, layout
