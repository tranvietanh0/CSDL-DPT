"""Kiểm tra chất lượng ảnh đã tách nền và quản lý danh sách ảnh minh họa.

clean_candidates() chọn ảnh có vùng cây ít chạm mép, phần gốc hẹp, vùng cây chính liền mạch và độ bão hòa đủ lớn.
REPORT_EXAMPLES chứa ảnh đã duyệt để minh họa. SEGMENTATION_EXAMPLES dùng cho hình phân đoạn.
background_fractions() đo phần nền trắng trong khung bao cây và trên toàn ảnh để diễn giải GLCM và DCT.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from . import config

WHITE_MIN = 239      # Coi điểm ảnh có trung bình RGB vượt ngưỡng là nền trắng, có xét sai số nén JPEG.
EDGE_BAND = 3        # Số hàng hoặc cột sát mỗi mép ảnh dùng để kiểm tra.
EDGE_MAX = 0.03      # Vùng cây được chạm tối đa 3% chiều dài mỗi mép.
BASE_FRAC = 0.05     # Dải đáy chiếm 5% chiều cao khung bao.
BASE_MAX = 0.60      # Vùng cây chiếm tối đa 60% chiều rộng ở dải đáy.
MAIN_MIN = 0.95      # Thành phần liên thông lớn nhất chứa tối thiểu 95% điểm ảnh cây.
SAT_MIN = 0.08       # Độ bão hòa trung bình tối thiểu của các điểm ảnh cây.

# Ảnh minh họa đã duyệt, giữ thứ tự hiển thị của hình báo cáo.
REPORT_EXAMPLES = [
    "tree_0021.jpg", "tree_0010.jpg", "tree_0041.jpg", "tree_0066.jpg", "tree_0135.jpg", "tree_0017.jpg",
    "tree_0009.jpg", "tree_0110.jpg", "tree_0178.jpg", "tree_0522.jpg", "tree_0319.jpg", "tree_0657.jpg",
    "tree_0377.jpg", "tree_0251.jpg", "tree_0252.jpg", "tree_0304.jpg", "tree_0339.jpg", "tree_0407.jpg",
    "tree_0452.jpg", "tree_0530.jpg", "tree_0549.jpg", "tree_0581.jpg", "tree_0584.jpg", "tree_0351.jpg",
]
SEGMENTATION_EXAMPLES = ["tree_0021.jpg", "tree_0110.jpg", "tree_0319.jpg", "tree_0041.jpg", "tree_0584.jpg"]


def tree_pixels(rgb: np.ndarray) -> np.ndarray:
    """Ước lượng các điểm ảnh cây từ ảnh đã tách nền dựa trên ngưỡng màu trắng."""
    return rgb.mean(axis=2) < WHITE_MIN


def measure(rgb: np.ndarray) -> dict:
    fg = cv2.morphologyEx(tree_pixels(rgb).astype(np.uint8), cv2.MORPH_OPEN,   # Bỏ các cụm điểm ảnh rời nhỏ trước khi đo.
                          np.ones((3, 3), np.uint8)).astype(bool)
    if not fg.any():
        return {"edge": 1.0, "base": 1.0, "main": 0.0, "saturation": 0.0}
    ys, xs = np.where(fg)
    t, b, l, r = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    # Đo tỷ lệ chạm ở bốn mép và lấy giá trị cao nhất.
    edge = max(fg[:EDGE_BAND].any(0).mean(), fg[-EDGE_BAND:].any(0).mean(),
               fg[:, :EDGE_BAND].any(1).mean(), fg[:, -EDGE_BAND:].any(1).mean())
    # Đo phần chiều rộng có cây tại đáy khung bao để phát hiện dải nền còn sót.
    base = fg[b - max(1, int((b - t) * BASE_FRAC)):b, l:r].any(0).mean()
    # Đo tỷ lệ điểm thuộc thành phần liên thông lớn nhất và độ bão hòa của cây.
    _, _, stats, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), 8)
    main = stats[1:, cv2.CC_STAT_AREA].max() / fg.sum()
    sat = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1][fg].mean() / 255.0
    return {"edge": float(edge), "base": float(base), "main": float(main), "saturation": float(sat)}


def is_clean(m: dict) -> bool:
    return m["edge"] <= EDGE_MAX and m["base"] <= BASE_MAX and m["main"] >= MAIN_MIN and m["saturation"] >= SAT_MIN


def _load(filename: str) -> np.ndarray:
    return np.asarray(Image.open(config.NOBG_DIR / filename).convert("RGB"))


def clean_candidates(filenames: list[str]) -> list[str]:
    """Trả về các ảnh qua bộ lọc tách nền để có thể duyệt thủ công tiếp."""
    return [f for f in filenames if is_clean(measure(_load(f)))]


def background_fractions(filenames: list[str]) -> dict:
    """Tính các phân vị 25, 50 và 75 của tỷ lệ nền trắng trong khung bao và toàn ảnh."""
    from .segment import mask_bbox

    bbox, image = [], []
    for f in filenames:
        fg = tree_pixels(_load(f))
        t, l, b, r = mask_bbox(fg)
        bbox.append(1.0 - float(fg[t:b, l:r].mean()))
        image.append(1.0 - float(fg.mean()))
    pct = lambda v: {str(q): float(np.percentile(v, q)) for q in (25, 50, 75)}  # noqa: E731
    return {"n": len(filenames), "bbox": pct(bbox), "image": pct(image)}


if __name__ == "__main__":
    from . import db

    conn = db.connect()
    names = [im["filename"] for im in db.list_images(conn)]
    conn.close()
    ok = clean_candidates(names)
    print(f"[quality] {len(ok)}/{len(names)} anh qua kiem tra tach nen sach")
    bad = [f for f in REPORT_EXAMPLES if f not in ok]
    print("[quality] REPORT_EXAMPLES deu dat" if not bad else f"[quality] KHONG dat: {bad}")
