"""Kiem tra chat luong anh da tach nen va danh sach anh minh hoa cho bao cao (Bao cao 1, muc 2.2, 3.4, 3.6).

1. Kiem tra tu dong "tach nen sach" tren anh luu trong CSDL (data/images_nobg, cay tren nen trang):
     - cay khong cham mep anh       : moi mep, ti le chieu dai bi vung cay cham vao <= EDGE_MAX
     - khong dinh dai nen o goc      : dai 5% duoi cung cua khung bao, ti le be rong bi chiem <= BASE_MAX
                                       (goc cay hep; tham co / hang cay bui con sot thi phu ngang ca khung)
     - chi gom mot vung lien         : thanh phan lien thong lon nhat chiem >= MAIN_MIN so diem anh cay
     - khong phai anh den trang      : do bao hoa trung binh cua diem anh cay >= SAT_MIN
   -> clean_candidates() tra ve cac anh qua ca 4 dieu kien.

2. REPORT_EXAMPLES: anh minh hoa dung trong bao cao (hinh 1 - anh tieu bieu, vi du A/B/C o muc 3.8), do nhom duyet
   lai bang mat trong cac anh qua kiem tra tu dong, chon trai deu cac chi va trang thai la.
   SEGMENTATION_EXAMPLES: 5 anh trong so do dung cho hinh minh hoa tach nen (muc 3.6).

3. background_fractions(): ti le nen trang trong khung bao cua cay va trong toan anh, dung de neu ro rang khoi
   GLCM (tinh tren khung bao) va DCT (tinh tren toan anh) cua bo ket cau co chua nen trang (muc 3.4).

    python -m treedb.quality        -> in so anh qua kiem tra va kiem tra REPORT_EXAMPLES deu dat
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from . import config

WHITE_MIN = 239      # diem anh co trung binh 3 kenh >= nguong nay duoc coi la nen trang (JPEG lam nen khong con 255)
EDGE_BAND = 3        # so hang / cot sat mep anh duoc xet
EDGE_MAX = 0.03      # vung cay cham <= 3% chieu dai moi mep
BASE_FRAC = 0.05     # dai duoi cung = 5% chieu cao khung bao
BASE_MAX = 0.60      # dai duoi cung bi chiem <= 60% be rong khung bao
MAIN_MIN = 0.95      # thanh phan lien thong lon nhat >= 95% diem anh cay
SAT_MIN = 0.08       # do bao hoa trung binh cua cay >= 8% (anh den trang ~ 0)

# Anh minh hoa da duyet bang mat (thu tu = thu tu hien thi o hinh 1: anh co nhan theo chi, roi anh chua ro chi)
REPORT_EXAMPLES = [
    "tree_0021.jpg", "tree_0010.jpg", "tree_0041.jpg", "tree_0066.jpg", "tree_0135.jpg", "tree_0017.jpg",
    "tree_0009.jpg", "tree_0110.jpg", "tree_0178.jpg", "tree_0522.jpg", "tree_0319.jpg", "tree_0657.jpg",
    "tree_0377.jpg", "tree_0251.jpg", "tree_0252.jpg", "tree_0304.jpg", "tree_0339.jpg", "tree_0407.jpg",
    "tree_0452.jpg", "tree_0530.jpg", "tree_0549.jpg", "tree_0581.jpg", "tree_0584.jpg", "tree_0351.jpg",
]
SEGMENTATION_EXAMPLES = ["tree_0021.jpg", "tree_0110.jpg", "tree_0319.jpg", "tree_0041.jpg", "tree_0584.jpg"]


def tree_pixels(rgb: np.ndarray) -> np.ndarray:
    """Diem anh cay cua anh da tach nen (khong phai nen trang)."""
    return rgb.mean(axis=2) < WHITE_MIN


def measure(rgb: np.ndarray) -> dict:
    fg = cv2.morphologyEx(tree_pixels(rgb).astype(np.uint8), cv2.MORPH_OPEN,   # bo nhieu le truoc khi xet
                          np.ones((3, 3), np.uint8)).astype(bool)
    if not fg.any():
        return {"edge": 1.0, "base": 1.0, "main": 0.0, "saturation": 0.0}
    ys, xs = np.where(fg)
    t, b, l, r = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    edge = max(fg[:EDGE_BAND].any(0).mean(), fg[-EDGE_BAND:].any(0).mean(),
               fg[:, :EDGE_BAND].any(1).mean(), fg[:, -EDGE_BAND:].any(1).mean())
    base = fg[b - max(1, int((b - t) * BASE_FRAC)):b, l:r].any(0).mean()
    _, _, stats, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), 8)
    main = stats[1:, cv2.CC_STAT_AREA].max() / fg.sum()
    sat = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1][fg].mean() / 255.0
    return {"edge": float(edge), "base": float(base), "main": float(main), "saturation": float(sat)}


def is_clean(m: dict) -> bool:
    return m["edge"] <= EDGE_MAX and m["base"] <= BASE_MAX and m["main"] >= MAIN_MIN and m["saturation"] >= SAT_MIN


def _load(filename: str) -> np.ndarray:
    return np.asarray(Image.open(config.NOBG_DIR / filename).convert("RGB"))


def clean_candidates(filenames: list[str]) -> list[str]:
    """Cac anh (trong filenames) qua kiem tra tach nen sach - danh sach de duyet bang mat."""
    return [f for f in filenames if is_clean(measure(_load(f)))]


def background_fractions(filenames: list[str]) -> dict:
    """Ti le nen trang trong khung bao cua cay va trong toan anh (anh luu trong CSDL): phan vi 25/50/75."""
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
