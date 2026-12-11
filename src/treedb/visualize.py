"""Vẽ mẫu dữ liệu, phân đoạn, sơ đồ khối, đặc trưng và kết quả đánh giá.

scripts/make_figures.py lưu các hình báo cáo bằng Matplotlib.
Giao diện web dùng lại plot_query_features() để vẽ giá trị trung gian.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from matplotlib.ticker import ScalarFormatter  # noqa: E402
from PIL import Image  # noqa: E402

from . import config, db  # noqa: E402
from .features import load_rgb, split_blocks  # noqa: E402
from .segment import overlay, remove_background  # noqa: E402

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["font.size"] = 9
GROUP_VI = {"broadleaf": "lá rộng", "conifer": "lá kim", "unknown": "chưa rõ"}
SET_TITLE_VI = {"color": "Màu sắc", "shape": "Hình dạng", "texture": "Kết cấu / bố cục", "deep": "Embedding sâu"}


class _CommaFormatter(ScalarFormatter):
    """Định dạng nhãn trục số bằng dấu phẩy thập phân."""

    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace(".", ",")


# Dùng dấu phẩy thập phân để thống nhất với báo cáo tiếng Việt.
def _vi_decimal(fig):
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if type(axis.get_major_formatter()) is ScalarFormatter:
                axis.set_major_formatter(_CommaFormatter())

SET_VI = {"color": "màu sắc", "shape": "hình dạng", "texture": "kết cấu", "deep": "embedding"}
BACKEND_VI = {"linear": "quét tuyến tính", "kdtree": "cây k-d", "rtree": "cây R", "quadtree": "cây tứ phân",
              "kmeans": "K-means"}
CONFIG_VI = {"color": "Màu sắc", "shape": "Hình dạng", "texture": "Kết cấu", "deep": "Embedding",
             "handcrafted(color+shape+texture)": "3 bộ thủ công",
             "combined(default)": "4 bộ, trọng số mặc định",
             "combined(equal)": "4 bộ, trọng số đều",
             "color+shape": "Màu + hình dạng", "deep+shape": "Embedding + hình dạng",
             "deep+color+shape": "Embedding + màu + hình dạng"}


def _vn(x: float, nd: int) -> str:
    """Định dạng số thập phân theo quy ước tiếng Việt."""
    return f"{x:.{nd}f}".replace(".", ",")


# Tạo thư mục đích khi cần, lưu hình PNG và trả về đường dẫn.
def _save(fig, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    _vi_decimal(fig)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------------------
# Bộ dữ liệu.
# ---------------------------------------------------------------------------------------
def plot_dataset_samples(out, n: int = 24, seed: int = 1, filenames: list[str] | None = None):
    """Ghép bảng ảnh mẫu từ danh sách filenames hoặc lấy mẫu ngẫu nhiên."""
    conn = db.connect()
    in_db = {i["filename"] for i in db.list_images(conn)}    # Lấy danh sách ảnh từ các bản ghi đã qua cổng kiểm soát.
    conn.close()                                             # Thư mục ảnh tách nền còn chứa các ảnh bị loại sau bước phân đoạn.
    rows = [r for r in csv.DictReader(open(config.MANIFEST, encoding="utf-8")) if r["filename"] in in_db]
    if filenames:
        pos = {r["filename"]: i for i, r in enumerate(rows)}
        pick = [pos[f] for f in filenames if f in pos][:n]
    else:
        pick = np.random.default_rng(seed).choice(len(rows), size=min(n, len(rows)), replace=False)
    cols = 6
    r = int(np.ceil(len(pick) / cols))
    fig, axes = plt.subplots(r, cols, figsize=(cols * 2.2, r * 2.4))
    for ax, i in zip(axes.flat, pick):
        row = rows[i]
        ax.imshow(Image.open(config.NOBG_DIR / row["filename"]))
        ax.set_title(f"{row['filename']}\n{row['genus'] or '(chưa rõ chi)'}", fontsize=7)
        ax.axis("off")
    for ax in axes.flat[len(pick):]:
        ax.axis("off")
    fig.suptitle(f"Ảnh tiêu biểu trong CSDL ({config.IMAGE_SIZE}×{config.IMAGE_SIZE}, đã tách nền)" if filenames
                 else f"Mẫu ảnh trong CSDL ({config.IMAGE_SIZE}×{config.IMAGE_SIZE}, đã tách nền)")
    return _save(fig, out)


# Vẽ thống kê chi, nhóm hình thái, giấy phép và tỷ lệ vùng cây.
def plot_dataset_stats(conn, out):
    ids, C = db.get_feature_matrix(conn, "color")
    _, S = db.get_feature_matrix(conn, "shape")
    imgs = db.get_images(conn, ids.tolist())
    lay_c = {n: d for n, d in db.list_feature_sets(conn)[0]["layout"]} if False else None  # noqa: F841
    # Chín chiều cuối của bộ màu là các moment của ba kênh HSV.
    mom = C[:, -9:]
    hue, sat, val = mom[:, 0] * 360, mom[:, 1], mom[:, 2]
    cov = np.array([imgs[int(i)].get("fg_coverage") or 0 for i in ids])
    aspect = S[:, 1]
    solidity = S[:, 3]
    groups = [imgs[int(i)].get("group_label") or "unknown" for i in ids]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
    axes[0, 0].hist(hue, bins=36, color="#4c9a2a")
    axes[0, 0].set_title("Sắc độ (Hue) trung bình vùng cây (°)")
    axes[0, 1].hist(sat, bins=30, color="#e0a800")
    axes[0, 1].set_title("Độ bão hoà (S) trung bình vùng cây")
    axes[0, 2].hist(val, bins=30, color="#555")
    axes[0, 2].set_title("Độ sáng (V) trung bình vùng cây")
    axes[1, 0].hist(cov, bins=30, color="#2a7fbf")
    axes[1, 0].set_title("Tỉ lệ diện tích vùng cây / ảnh")
    axes[1, 1].hist(np.clip(aspect, 0, 3), bins=30, color="#b04a9a")
    axes[1, 1].set_title("Tỉ lệ cao/rộng của hình chữ nhật cơ bản")
    cnt = {g: groups.count(g) for g in ("broadleaf", "conifer", "unknown") if g in groups}
    axes[1, 2].bar([GROUP_VI[g] for g in cnt], list(cnt.values()), color=["#4c9a2a", "#1f5f3f", "#999"][:len(cnt)])
    axes[1, 2].set_title("Số ảnh theo nhóm hình thái")
    for ax in axes.flat:
        ax.grid(alpha=0.3)
    fig.suptitle("Thống kê điểm giống / khác nhau giữa các ảnh cây trong bộ dữ liệu")
    fig.tight_layout()
    return _save(fig, out)


# Minh họa lần lượt ảnh gốc, mặt nạ và ảnh đã tách nền.
def plot_segmentation_examples(out, filenames: list[str]):
    fig, axes = plt.subplots(3, len(filenames), figsize=(2.6 * len(filenames), 8.0))
    for j, fn in enumerate(filenames):
        rgb = load_rgb(config.IMG_DIR / fn)
        clean, m, _, _ = remove_background(rgb)
        axes[0, j].imshow(rgb)
        axes[0, j].set_title(fn, fontsize=8)
        axes[1, j].imshow(overlay(rgb, m))
        axes[1, j].set_title(f"mặt nạ hình bao = {m.mean():.1%}", fontsize=8)
        axes[2, j].imshow(clean)
        axes[2, j].set_title("ảnh lưu trong CSDL", fontsize=8)
        for ax in axes[:, j]:
            ax.axis("off")
    fig.suptitle("Tách nền (SegFormer lớp tree + lọc hình thái): ảnh chuẩn hoá (trên), mặt nạ hình bao (giữa, đỏ), "
                 "ảnh đã tách nền trên nền trắng (dưới)")
    fig.tight_layout()
    return _save(fig, out)


# ---------------------------------------------------------------------------------------
# Sơ đồ khối hệ thống.
# ---------------------------------------------------------------------------------------
def _box(ax, x, y, w, h, text, fc="#e8f1fb", ec="#2a5d9f", fs=8.5):
    """Vẽ khối bo góc theo đúng khung tọa độ và kích thước đã cho."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012", fc=fc, ec=ec, lw=1.3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.25)


def _arrow(ax, x1, y1, x2, y2, text="", fs=7, color="#333", ls="-"):
    """Vẽ mũi tên với nhãn ở giữa, phía trên đoạn nối."""
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, lw=1.1, color=color,
                                 linestyle=ls, shrinkA=0, shrinkB=0))
    if text:
        ax.text((x1 + x2) / 2, max(y1, y2) + 0.012, text, ha="center", va="bottom", fontsize=fs, color=color,
                linespacing=1.1)


def _row(ax, x0, x1, y, h, specs, labels, fs=8.5):
    """Xếp các khối cách đều trên một hàng, nối mũi tên và trả về vị trí, chiều rộng của mỗi khối."""
    widths = [w for w, *_ in specs]
    gap = (x1 - x0 - sum(widths)) / (len(specs) - 1)
    pos, x = [], x0
    for w, text, *style in specs:
        _box(ax, x, y, w, h, text, *style, fs=fs)
        pos.append((x, w))
        x += w + gap
    for (xa, wa), (xb, _), lab in zip(pos, pos[1:], labels):
        _arrow(ax, xa + wa, y + h / 2, xb, y + h / 2, lab)
    return pos


# Vẽ hai giai đoạn gồm nạp CSDL và xử lý truy vấn cho yêu cầu 4a.
def plot_block_diagram(out):
    fig, ax = plt.subplots(figsize=(15, 7.9))
    ax.set_xlim(0, 1)
    ax.set_ylim(0.02, 0.95)
    ax.axis("off")
    blue, yellow, green, red = ("#e8f1fb", "#2a5d9f"), ("#fff2cc", "#b8860b"), ("#e2f0d9", "#3a7d2c"),         ("#fde9d9", "#c0504d")

    # Khung giai đoạn ngoại tuyến, với tiêu đề nằm phía trên.
    ax.text(0.012, 0.925, "GIAI ĐOẠN NGOẠI TUYẾN (xây dựng CSDL)", fontsize=10.5, weight="bold", color="#1f4e79")
    ax.add_patch(FancyBboxPatch((0.01, 0.55), 0.98, 0.36, boxstyle="round,pad=0,rounding_size=0.01", fc="none",
                                ec="#1f4e79", ls="--", lw=1))
    y, h = 0.725, 0.14
    pos = _row(ax, 0.025, 0.975, y, h, [
        (0.14, "1. Thu thập ảnh\n(Wikimedia Commons,\nlọc theo quy tắc)", *blue),
        (0.14, "2. Tiền xử lý\n(EXIF, RGB, cắt giữa\n512×512, khử trùng lặp)", *blue),
        (0.14, "3. Tách nền\n(SegFormer, dự phòng\nGrabCut) → cây trên\nnền trắng", *blue),
        (0.145, "4. Trích rút đặc trưng\nmàu (369), hình dạng\n(113), kết cấu (85),\nembedding (1280)", *blue),
        (0.14, "5. CSDL SQLite\nimages, feature_sets,\nfeatures", *yellow),
    ], ["ảnh thô +\nsiêu dữ liệu", "ảnh\n512×512", "ảnh tách nền\n+ mặt nạ", "4 vector\nđặc trưng"])
    x5, w5 = pos[4]
    x6, w6 = x5 - 0.05, w5 + 0.05
    _box(ax, x6, 0.575, w6, 0.10, "6. Chuẩn hoá và chỉ mục\nmean/std/scale; PCA + cây k-d,\ncây R, cây tứ phân; K-means",
         *green, fs=8)
    _arrow(ax, x5 + w5 / 2, y, x5 + w5 / 2, 0.675)
    ax.text(x5 + w5 / 2 - 0.008, 0.70, "ma trận\nđặc trưng", ha="right", va="center", fontsize=7, color="#333")
    ax.text(x6 - 0.008, 0.625, "→ feature_stats, indexes,\n    image_clusters", ha="right", va="center",
            fontsize=7, color="#333")

    # Khung giai đoạn trực tuyến.
    ax.text(0.012, 0.505, "GIAI ĐOẠN TRỰC TUYẾN (truy vấn)", fontsize=10.5, weight="bold", color="#7b2d00")
    ax.add_patch(FancyBboxPatch((0.01, 0.03), 0.98, 0.46, boxstyle="round,pad=0,rounding_size=0.01", fc="none",
                                ec="#7b2d00", ls="--", lw=1))
    y2, h2 = 0.30, 0.14
    q = _row(ax, 0.025, 0.975, y2, h2, [
        (0.10, "Ảnh truy vấn\n(cây mới)", *red),
        (0.13, "Q1. Tiền xử lý\n+ tách nền\n(như khối 2–3)", *blue),
        (0.12, "Q2. Trích rút\nđặc trưng\n(như khối 4)", *blue),
        (0.15, "Q3. Chọn ứng viên\nquét tuyến tính / cây k-d /\ncây R / tứ phân / K-means\n+ lọc siêu dữ liệu", *blue),
        (0.15, "Q4. Tính khoảng cách\nL1, L2, cosine;\nd̃ₛ = dₛ/scaleₛ\nD = Σ wₛ·d̃ₛ", *blue),
        (0.10, "Q5. Xếp hạng\nsim = 1/(1+D)\ntop-5", *green),
    ], ["ảnh", "ảnh +\nmặt nạ", "vector q", "tập ứng\nviên", "D"], fs=8)
    (xq2, wq2), (xq3, wq3), (xq4, wq4), (xq5, wq5) = q[2], q[3], q[4], q[5]
    yb, hb = 0.11, 0.09
    _box(ax, xq3 + 0.01, yb, (xq4 + wq4 - 0.03) - (xq3 + 0.01), hb,
         "CSDL đặc trưng + thống kê + chỉ mục (chỉ đọc)", *yellow, fs=8)
    _arrow(ax, xq3 + wq3 / 2, yb + hb, xq3 + wq3 / 2, y2)
    _arrow(ax, xq4 + wq4 / 2, yb + hb, xq4 + wq4 / 2, y2)
    xr = xq4 + wq4 - 0.005
    _box(ax, xr, yb, (0.975 - xr), hb, "Kết quả: 5 ảnh,\nđộ tương đồng, giá trị\ntrung gian; ghi query_log",
         *red, fs=7.5)
    _arrow(ax, xq5 + wq5 / 2, y2, xq5 + wq5 / 2, yb + hb)
    # Vẽ đường phản hồi liên quan từ kết quả về vector truy vấn.
    fb, yl = "#c0504d", 0.06
    xs, xe = xr + (0.975 - xr) / 2, xq2 + wq2 / 2
    ax.plot([xs, xs, xe], [yb, yl, yl], color=fb, lw=1.2, ls="--")
    _arrow(ax, xe, yl, xe, y2, color=fb, ls="--")
    ax.text((xs + xe) / 2, yl + 0.008, "phản hồi liên quan: người dùng đánh dấu R/N → Rocchio cập nhật vector q",
            ha="center", va="bottom", fontsize=7.5, color=fb)
    ax.set_title("Sơ đồ khối hệ thống lưu trữ và tìm kiếm ảnh cây theo nội dung (CBIR)", fontsize=12)
    return _save(fig, out)


# ---------------------------------------------------------------------------------------
# Giá trị đặc trưng của một ảnh.
# ---------------------------------------------------------------------------------------
# Vẽ các đặc trưng trung gian như HSV, lưới hình dạng, bề rộng theo dải và LBP.
def plot_query_features(res: dict, out):
    q = res["query"]
    rgb, mask = q["rgb"], q["mask"]
    F = q["features"]
    fig = plt.figure(figsize=(14, 8))
    gs = fig.add_gridspec(3, 4, hspace=0.55, wspace=0.3)
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(q.get("original", rgb))
    ax.set_title("Ảnh truy vấn (đã chuẩn hoá)")
    ax.axis("off")
    ax = fig.add_subplot(gs[0, 1])
    ax.imshow(rgb)
    ax.set_title(f"Sau tách nền (vùng cây {mask.mean():.1%})")
    ax.axis("off")
    if "color" in F:
        b = F["color"]["blocks"]
        ax = fig.add_subplot(gs[0, 2:])
        ax.bar(range(72), b["hsv_fg"], color="#4c9a2a", width=1.0)
        ax.set_title("Màu: biểu đồ HSV 8×3×3 = 72 ô của vùng cây (chuẩn hoá L1)")
        ax.set_xlabel("ô màu j (H·9 + S·3 + V)")
        ax = fig.add_subplot(gs[1, 0])
        ax.bar(range(144), b["hsv_grid"], color="#2a7f2a", width=1.0)
        for k in range(1, 9):
            ax.axvline(16 * k - 0.5, color="#999", lw=0.5)
        ax.set_title("Màu: lưới 3×3 trên hộp bao cây (9 × 16 ô)")
    if "shape" in F:
        b = F["shape"]["blocks"]
        ax = fig.add_subplot(gs[1, 1])
        ax.imshow(b["grid"].reshape(8, 8), cmap="Greens", vmin=0, vmax=1)
        ax.set_title("Hình dạng: lưới 8×8 (>15% → 1)")
        ax.set_xticks([])
        ax.set_yticks([])
        ax = fig.add_subplot(gs[1, 2])
        ax.plot(b["profile"], range(16), marker="o", color="#1f5f3f")
        ax.invert_yaxis()
        ax.set_title("Hình dạng: profile bề rộng (đỉnh→gốc)")
        ax.set_xlabel("tỉ lệ bề rộng")
        ax.grid(alpha=0.3)
        ax = fig.add_subplot(gs[1, 3])
        names = ["area", "h/w", "extent", "solid.", "ecc.", "major", "minor", "orient", "dx", "dy"]
        ax.bar(names, b["region"], color="#b04a9a")
        ax.set_title("Hình dạng: đo vùng + tâm sai")
        ax.tick_params(axis="x", labelrotation=60, labelsize=7)
    if "texture" in F:
        b = F["texture"]["blocks"]
        ax = fig.add_subplot(gs[2, 0])
        ax.bar(range(28), b["lbp"], color="#555", width=1.0)
        ax.set_title("LBP (10 + 18 ô)")
        ax = fig.add_subplot(gs[2, 1])
        ax.bar(range(8), b["edge"][:8], color="#c0504d")
        ax.set_title(f"Hướng cạnh (8 ô), mật độ={b['edge'][8]:.2f}")
        ax = fig.add_subplot(gs[2, 2])
        d = np.zeros(36)
        d[1:] = b["dct"]
        ax.imshow(d.reshape(6, 6), cmap="coolwarm")
        ax.set_title("DCT 6×6 tần số thấp (bỏ DC)")
        ax.set_xticks([])
        ax.set_yticks([])
        ax = fig.add_subplot(gs[2, 3])
        names = ["contrast", "dissim.", "homog.", "energy", "corr."]
        g = b["glcm"].reshape(5, 2)
        ax.bar(np.arange(5) - 0.2, g[:, 0], width=0.4, label="d=1")
        ax.bar(np.arange(5) + 0.2, g[:, 1], width=0.4, label="d=3")
        ax.set_xticks(range(5))
        ax.set_xticklabels(names, fontsize=7)
        tam = [round(float(x), 2) for x in b["tamura"]]
        ax.set_title(f"GLCM; Tamura={tam}", fontsize=8)
        ax.legend(fontsize=7)
    fig.suptitle("Giá trị đặc trưng trung gian của ảnh truy vấn", fontsize=12)
    return _save(fig, out)


# Ghép ảnh truy vấn với top-5 và biểu đồ đóng góp của từng bộ.
def plot_query_result(res: dict, out):
    q = res["query"]
    rows = res["results"]
    sets = [s for s in res["sets"] if s in rows[0]["per_set"]]
    n = len(rows)
    fig = plt.figure(figsize=(2.5 * (n + 1), 6.2))
    gs = fig.add_gridspec(2, n + 1, height_ratios=[1.35, 1], hspace=0.35)
    ax = fig.add_subplot(gs[0, 0])
    if "rgb" in q:
        ax.imshow(q["rgb"])
    else:
        ax.imshow(Image.open(db.image_file(db.get_image(db.connect(), q["image_id"]))))
    ax.set_title("Ảnh truy vấn", color="#c0504d", weight="bold")
    ax.axis("off")
    for j, r in enumerate(rows, start=1):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(Image.open(db.image_file(r)))
        ax.set_title(f"#{r['rank']}  sim = {_vn(r['similarity'], 3)}\n{r['filename']}  {r['genus'] or ''}",
                     fontsize=8)
        ax.axis("off")
    ax = fig.add_subplot(gs[1, :])
    x = np.arange(n)
    bottom = np.zeros(n)
    colors = {"color": "#4c9a2a", "shape": "#b04a9a", "texture": "#e0a800", "deep": "#2a7fbf"}
    for s in sets:
        c = np.array([r["per_set"][s]["contrib"] for r in rows])
        ax.bar(x, c, bottom=bottom, width=0.6, color=colors.get(s, "#999"),
               label=f"{SET_VI.get(s, s)} (w = {_vn(res['weights'][s], 2)})")
        bottom += c
    for i, r in enumerate(rows):
        ax.text(i, bottom[i] + 0.015 * bottom.max(), f"D = {_vn(r['distance'], 3)}", ha="center", va="bottom",
                fontsize=8)
    ax.set_ylim(0, bottom.max() * 1.15)          # Chừa khoảng trống cho nhãn D trên đỉnh cột.
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([f"#{r['rank']}" for r in rows])
    ax.set_ylabel("D = Σ wₛ·dₛ/scaleₛ")
    ax.set_title(f"Đóng góp của từng bộ đặc trưng vào khoảng cách ({BACKEND_VI.get(res['backend'], res['backend'])}, "
                 f"ứng viên {res['n_candidates']}/{res['n_database']})", fontsize=9)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.005, 1.0), borderaxespad=0)   # Đặt chú giải ngoài vùng vẽ.
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, out)


# ---------------------------------------------------------------------------------------
# Đánh giá và phân cụm.
# ---------------------------------------------------------------------------------------
# Vẽ P@5 theo bộ đặc trưng và phương án tìm kiếm từ kết quả đánh giá.
def plot_evaluation(report: dict, out):
    fs = report["feature_sets"]
    names = list(fs)
    k = report["k"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.7, 1]})
    x = np.arange(len(names))
    ax = axes[0]
    bars = [("p_at_k", f"P@{k} (cùng chi)", "#2a7fbf"), ("p_at_k_other_author", f"P@{k} khác tác giả", "#9ecae1"),
            ("p_at_1", "P@1", "#4c9a2a"), ("ap_at_k", f"mAP@{k}", "#e0a800"),
            ("group_p_at_k", f"P@{k} (cùng nhóm)", "#b04a9a")]
    bars = [b for b in bars if all(b[0] in fs[n] for n in names)]
    w = 0.8 / len(bars)
    for j, (key, label, color) in enumerate(bars):
        ax.bar(x - 0.4 + w / 2 + j * w, [fs[n][key] for n in names], width=w, label=label, color=color)
    ax.axhline(report["random_baseline"]["p_at_k"], color="#2a7fbf", ls="--", lw=1, label="ngẫu nhiên (chi)")
    ax.axhline(report["random_baseline"]["group_p_at_k"], color="#b04a9a", ls=":", lw=1, label="ngẫu nhiên (nhóm)")
    ax.set_xticks(x)
    ax.set_xticklabels([CONFIG_VI.get(n, n) for n in names], rotation=30, ha="right", fontsize=7.5)
    ax.set_ylim(0, 1)
    ax.set_title(f"Độ chính xác theo bộ đặc trưng ({report['n_queries']} truy vấn leave-one-out)")
    ax.legend(fontsize=7, ncol=2, loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: _vn(v, 1)))
    ax = axes[1]
    be = report["backends"]
    bn = list(be)
    ax.bar(np.arange(len(bn)) - 0.2, [be[b]["recall_vs_linear"] for b in bn], width=0.4, color="#2a7fbf",
           label=f"Recall@{k} so với quét tuyến tính")
    ax.bar(np.arange(len(bn)) + 0.2, [be[b]["p_at_k"] for b in bn], width=0.4, color="#4c9a2a", label=f"P@{k}")
    for i, b in enumerate(bn):
        ax.text(i, 1.02, f"{_vn(be[b]['ms_per_query'], 2)} ms", ha="center", fontsize=8)
    ax.set_xticks(range(len(bn)))
    ax.set_xticklabels([BACKEND_VI.get(b, b) for b in bn], rotation=15, ha="right")
    ax.set_ylim(0, 1.32)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_title(f"So sánh các chỉ mục ({be['linear']['n_queries']} truy vấn)")
    ax.legend(fontsize=7, loc="upper center", ncol=2)
    ax.grid(axis="y", alpha=0.3)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: _vn(v, 1)))
    fig.tight_layout()
    return _save(fig, out)


# Chiếu các cụm K-means lên hai thành phần PCA đầu và kèm ảnh đại diện.
def plot_clusters(conn, out):
    from .index import FeatureSpace, KDTreeIndex, KMeansIndex
    space = FeatureSpace(conn)
    kd = KDTreeIndex(conn)
    km = KMeansIndex(conn)
    Z = kd.Z[:, :2]
    imgs = db.get_images(conn, space.ids.tolist())
    groups = np.array([imgs[int(i)].get("group_label") or "unknown" for i in space.ids])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sc = axes[0].scatter(Z[:, 0], Z[:, 1], c=km.labels, cmap="tab10", s=12)
    axes[0].set_title(f"Phân cụm K-means (K={km.meta['k']}) trên không gian PCA (2 thành phần đầu)")
    axes[0].legend(*sc.legend_elements(), title="cụm", fontsize=7, loc="best")
    for g, c in (("broadleaf", "#4c9a2a"), ("conifer", "#1f5f3f"), ("unknown", "#bbb")):
        m = groups == g
        axes[1].scatter(Z[m, 0], Z[m, 1], s=12, c=c, label=f"{GROUP_VI[g]} ({m.sum()})")
    axes[1].set_title("Cùng không gian, tô màu theo nhóm hình thái")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.set_xlabel("thành phần chính thứ nhất")
        ax.set_ylabel("thành phần chính thứ hai")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    return _save(fig, out)


def plot_feature_dims(conn, out):
    """Vẽ mỗi bộ ở một ô, mỗi khối thành thanh ngang có độ dài bằng số chiều."""
    fs = db.list_feature_sets(conn)
    colors = {"color": "#4c9a2a", "shape": "#b04a9a", "texture": "#b8860b", "deep": "#2a7fbf"}
    metric_vi = {"l1": "L1", "l2": "L2 (z-score)", "cosine": "cosine"}
    heights = [max(len(s["layout"]), 1) + 1.2 for s in fs]
    fig, axes = plt.subplots(len(fs), 1, figsize=(8.5, 0.42 * sum(heights) + 0.6),
                             gridspec_kw={"height_ratios": heights})
    for ax, s in zip(np.atleast_1d(axes), fs):
        names = [n for n, _ in s["layout"]][::-1]
        dims = [d for _, d in s["layout"]][::-1]
        ax.barh(range(len(dims)), dims, height=0.55, color=colors.get(s["set_name"], "#999"))
        for k, d in enumerate(dims):
            ax.text(d + max(dims) * 0.01, k, str(d), va="center", fontsize=8, color="#222")
        ax.set_yticks(range(len(names)), names, fontsize=8.5)
        ax.set_xlim(0, max(dims) * 1.12)
        ax.set_title(f"{SET_TITLE_VI.get(s['set_name'], s['set_name'])}: {s['dim']} chiều, độ đo "
                     f"{metric_vi.get(s['metric'], s['metric'])}", fontsize=9.5, loc="left")
        ax.tick_params(axis="x", labelsize=7.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.25)
    np.atleast_1d(axes)[-1].set_xlabel("số chiều của khối")
    fig.suptitle("Cấu trúc các khối trong từng bộ đặc trưng lưu trong CSDL", fontsize=11)
    fig.tight_layout()
    return _save(fig, out)


# Đọc báo cáo đánh giá từ JSON.
def load_report(path=None) -> dict:
    return json.loads(Path(path or config.RESULTS_DIR / "evaluation.json").read_text(encoding="utf-8"))
