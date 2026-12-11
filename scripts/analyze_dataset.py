"""Đánh giá bố cục và các hạn chế của bộ dữ liệu dùng trong Báo cáo 1 (mục 2.3 và 2.6).

Chạy python scripts/analyze_dataset.py để tạo results/dataset_quality.json và hình 18_dataset_limitations.png.
Đo mặt nạ cây bằng SegFormer để ước lượng mức chạm mép, tỷ lệ cây trong khung và độ bão hòa.
Thống kê thêm mất cân bằng nhãn chi, nguồn gán nhãn và láng giềng cùng tác giả theo embedding.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from treedb import config, db, segformer  # noqa: E402
from treedb.analysis import _block_slices  # noqa: E402
from treedb.collect import GENUS_RE  # noqa: E402
from treedb.features import load_rgb  # noqa: E402
from treedb.segment import foreground_mask, mask_bbox  # noqa: E402

OUT = config.RESULTS_DIR / "dataset_quality.json"
FIG_LIMIT = config.FIG_DIR / "18_dataset_limitations.png"

EDGE_BAND = 3            # Số hàng hoặc cột sát mỗi mép ảnh được xét.
TOP_CUT = 0.05           # Mặt nạ chạm hơn 5% chiều dài mép trên là dấu hiệu tán có thể bị cắt.
SMALL_TREE = 0.25        # Ngưỡng chiều cao để đánh dấu cây quá nhỏ trong khung.
GRAY_SAT = 0.04          # Độ bão hòa trung bình dưới 4% là dấu hiệu ảnh gần đơn sắc.
MIN_GENUS_BALANCE = 5    # Chỉ tính các chi có từ 5 ảnh khi đo độ mất cân bằng.
# Gộp Acacia và Vachellia khi trình bày bảng so sánh theo chi.
DISPLAY_GENERA = ["Populus", "Quercus", "Pinus", "Juglans", "Betula", "Alnus", "Tilia", "Acacia/Vachellia"]
INK = "#0b0b0b"


# Gộp hai nhãn của nhóm keo savan khi hiển thị.
def display_genus(g: str) -> str:
    return "Acacia/Vachellia" if g in ("Acacia", "Vachellia") else g


# Từ mặt nạ, đo mức chạm bốn mép, kích thước khung bao và tỷ lệ diện tích vùng cây.
# Dùng độ bão hòa trung bình để tìm ảnh gần đơn sắc.
def measure(rgb: np.ndarray) -> dict:
    mask, method = foreground_mask(rgb, return_method=True)
    H, W = mask.shape
    t, l, b, r = mask_bbox(mask)
    sat = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1].mean() / 255.0
    return {"method": method,
            "top": float(mask[:EDGE_BAND].any(0).mean()), "bottom": float(mask[-EDGE_BAND:].any(0).mean()),
            "left": float(mask[:, :EDGE_BAND].any(1).mean()), "right": float(mask[:, -EDGE_BAND:].any(1).mean()),
            "height": (b - t) / H, "width": (r - l) / W, "coverage": float(mask.mean()), "saturation": float(sat)}, mask


def label_sources(imgs: list[dict]) -> dict:
    """Phân nhóm nguồn nhãn chi tự động cho Bảng 5 của Báo cáo 1.

    solitary_category là nhãn đến từ danh mục “Solitary <chi>”.
    other_category là nhãn khớp một danh mục khác, chẳng hạn địa điểm hoặc nhóm cây.
    title_only là nhãn chỉ khớp tên tệp.
    ambiguous đếm ảnh có thông tin nguồn nhắc đến nhiều chi.
    """
    raw = {r["raw_id"]: r for r in csv.DictReader(open(config.RAW_MANIFEST, encoding="utf-8"))}
    man = {r["filename"]: r for r in csv.DictReader(open(config.MANIFEST, encoding="utf-8"))}
    out = {"solitary_category": 0, "other_category": 0, "title_only": 0, "ambiguous": 0}
    for im in imgs:
        g = im.get("genus")
        if not g:
            continue
        src = raw[man[im["filename"]]["raw_id"]]
        cats = [c for c in src["categories"].split("|") if c]
        if any(re.search(rf"Solitary\s+{g}\b", c) for c in cats):
            out["solitary_category"] += 1
        elif any(re.search(rf"\b{g}\b", c) for c in cats):
            out["other_category"] += 1
        else:
            out["title_only"] += 1
        out["ambiguous"] += len(set(GENUS_RE.findall(src["commons_title"] + " " + " ".join(cats)))) > 1
    return out


# Tính ma trận tương đồng cosine giữa các embedding và đặt đường chéo bằng -1 để bỏ chính ảnh truy vấn.
# Dùng láng giềng gần nhất để thống kê số ảnh có tác giả trùng với ảnh truy vấn.
def deep_neighbors(conn) -> tuple[np.ndarray, np.ndarray]:
    ids, X = db.get_feature_matrix(conn, "deep")
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    S = Xn @ Xn.T
    np.fill_diagonal(S, -1)
    return ids, S


def main():
    if not segformer.is_available():
        sys.exit("Can SegFormer (pip install onnxruntime) de tinh mat na vung cay")
    conn = db.connect()
    imgs = db.list_images(conn)
    # Đo trên ảnh còn nền trong data/images để quan sát các trường hợp tán chạm mép.
    per_image = {}
    for k, im in enumerate(imgs):
        m, mask = measure(load_rgb(config.IMG_DIR / im["filename"]))
        m["portrait"] = int(im["orig_height"]) > int(im["orig_width"])
        per_image[im["filename"]] = m
        if k % 100 == 0:
            print(f"[mask] {k}/{len(imgs)}", flush=True)

    names = [im["filename"] for im in imgs]
    P = per_image
    # Thống kê các dấu hiệu tán chạm mép, ảnh gốc dọc, cây nhỏ và ảnh gần đơn sắc.
    top_cut = [n for n in names if P[n]["top"] > TOP_CUT]
    portrait = [n for n in names if P[n]["portrait"]]
    small = [n for n in names if P[n]["height"] < SMALL_TREE]
    gray = [n for n in names if P[n]["saturation"] < GRAY_SAT]
    hgt = np.array([P[n]["height"] for n in names])
    cov = np.array([P[n]["coverage"] for n in names])

    # Lấy tỷ lệ cao/rộng của khung bao từ khối region của bộ hình dạng.
    sets = {f["set_name"]: f for f in db.list_feature_sets(conn)}
    sids, S = db.get_feature_matrix(conn, "shape")
    reg = S[:, _block_slices(sets["shape"]["layout"])["region"]]
    by_id = {im["image_id"]: im for im in imgs}
    aspect = reg[:, 1]

    # Đo độ mất cân bằng nhãn chi.
    genus = Counter(im.get("genus") or "" for im in imgs)
    labeled = {g: c for g, c in genus.items() if g}
    big = {g: c for g, c in labeled.items() if c >= MIN_GENUS_BALANCE}
    groups = Counter(im.get("group_label") or "unknown" for im in imgs)

    # Tìm ảnh gần nhất theo embedding và so khớp tác giả.
    dids, Sim = deep_neighbors(conn)
    author = np.array([by_id[int(i)].get("author") or "" for i in dids])
    nn = Sim.argmax(1)
    # Chỉ tính trường hợp có tên tác giả đã biết.
    same_author_nn = float(((author[nn] == author) & (author != "")).mean())

    # Thống kê hình dạng theo nhóm chi đã gộp để hiển thị.
    gstats = {}
    dg = np.array([display_genus(by_id[int(i)].get("genus") or "") for i in sids])
    fname = np.array([by_id[int(i)]["filename"] for i in sids])
    for g in DISPLAY_GENERA:
        sel = dg == g
        gstats[g] = {"n": int(sel.sum()), "aspect": float(aspect[sel].mean()), "solidity": float(reg[sel, 3].mean()),
                     "eccentricity": float(reg[sel, 4].mean()), "area": float(reg[sel, 0].mean()),
                     "height": float(np.mean([P[f]["height"] for f in fname[sel]]))}

    rep = {
        "n": len(names),
        "thresholds": {"top_cut": TOP_CUT, "small_tree": SMALL_TREE, "gray_saturation": GRAY_SAT},
        "segmentation": dict(Counter(P[n]["method"] for n in names)),
        "crown_cut_top": len(top_cut),
        "portrait": len(portrait),
        "crown_cut_top_portrait": sum(n in set(top_cut) for n in portrait),
        "crown_cut_top_landscape": sum(n in set(top_cut) for n in names if not P[n]["portrait"]),
        "small_tree": len(small),
        "below_third": int((hgt < 1 / 3).sum()),
        "grayscale": len(gray),
        "height_pct": {str(q): float(np.percentile(hgt, q)) for q in (0, 5, 25, 50, 75, 95, 100)},
        "coverage_pct": {str(q): float(np.percentile(cov, q)) for q in (0, 5, 50, 95, 100)},
        "aspect_pct": {str(q): float(np.percentile(aspect, q)) for q in (0, 5, 25, 50, 75, 95, 100)},
        "aspect_in_06_16": float(((aspect >= 0.6) & (aspect <= 1.6)).mean()),
        "labeled": sum(labeled.values()), "n_genera": len(labeled),
        "genus_counts": dict(sorted(labeled.items(), key=lambda kv: -kv[1])),
        "balance": {"min_images": MIN_GENUS_BALANCE, "n_genera": len(big), "n_images": sum(big.values()),
                    "max": max(big.values()), "max_genus": max(big, key=big.get),
                    "min": min(big.values()), "min_genus": min(big, key=big.get),
                    "ir": max(big.values()) / min(big.values())},
        "groups": dict(groups),
        "same_author_nn": same_author_nn,
        "labels": label_sources(imgs),
        "genus_stats": gstats,
        "images": P,
    }
    rep["examples"] = plot_limitations(names, P, Sim, dids, author, by_id, FIG_LIMIT)
    OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    conn.close()
    print(f"[quality] {OUT}")
    print(f"  tan cham mep tren: {len(top_cut)}/{len(names)} (anh goc doc {rep['crown_cut_top_portrait']}/"
          f"{len(portrait)}, ngang {rep['crown_cut_top_landscape']}/{len(names) - len(portrait)})")
    print(f"  cay < 1/4 anh: {len(small)}; den trang: {len(gray)}; anh gan nhat cung tac gia: {same_author_nn:.1%}")
    print(f"  IR (chi >= {MIN_GENUS_BALANCE} anh): {rep['balance']['ir']:.1f}")
    print(f"  nguon goc nhan chi: {rep['labels']}")
    print("[fig]", FIG_LIMIT)


def _tile(ax, path, title, color=INK):
    """Vẽ ảnh đã tách nền với viền xám mỏng để thấy khung ảnh trên nền trắng."""
    ax.imshow(load_rgb(path))
    ax.set_title(title, fontsize=9, color=color)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#aaaaaa")


def plot_limitations(names, P, Sim, dids, author, by_id, out) -> dict:
    """Minh họa ba hạn chế gồm tán bị cắt, cây quá nhỏ và các ảnh thuộc cùng loạt chụp."""
    # Chọn ảnh gốc dọc chạm mép trên, tránh mặt nạ phủ nhiều ở hai bên do dính cây nền.
    cut = sorted((n for n in names if P[n]["portrait"] and max(P[n]["left"], P[n]["right"]) < 0.5),
                 key=lambda n: -P[n]["top"])[:5]
    small = sorted(names, key=lambda n: P[n]["height"])[:5]
    # Chọn ảnh có bốn láng giềng tương đồng nhất cùng tác giả để minh họa một loạt chụp.
    order = np.argsort(-Sim, axis=1)[:, :4]
    same = (author[order] == author[:, None]).all(1) & (author != "")
    score = np.where(same, np.take_along_axis(Sim, order, 1).mean(1), -1)
    c = int(score.argmax())
    series = [by_id[int(dids[i])]["filename"] for i in [c, *order[c]]]
    rows = [("Tán bị cắt (ảnh gốc dọc)", cut, lambda n: f"{n[5:9]} · chạm mép trên {P[n]['top']:.0%}"),
            ("Cây nhỏ trong khung hình", small, lambda n: f"{n[5:9]} · cao {P[n]['height']:.0%} ảnh"),
            ("Loạt ảnh cùng tác giả, cùng nơi chụp", series, lambda n: f"{n[5:9]}")]
    fig, axes = plt.subplots(3, 5, figsize=(13, 8.4))
    for r, (label, files, cap) in enumerate(rows):
        for k, n in enumerate(files):
            _tile(axes[r, k], config.NOBG_DIR / n, cap(n))   # Dùng ảnh đã tách nền được CSDL tham chiếu.
        axes[r, 0].text(-0.08, 0.5, label, transform=axes[r, 0].transAxes, rotation=90, ha="right", va="center",
                        fontsize=10, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0.02, 0, 1, 1))
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return {"crown_cut": cut, "small": small, "series": series}


if __name__ == "__main__":
    main()
