"""Bao cao 2 - muc 4: he thong tim kiem anh tuong dong (noi dung 4a, 4b, 4c cua de bai)."""
from __future__ import annotations

import numpy as np

from build_docs import FIG
from report2_fmt import f3, nums, pct, vn
from docx_helpers import Report
from report2_worked import worked_example
from treedb.index import distance
from treedb import config
from treedb.visualize import BACKEND_VI

# Ten day du cua cac cau hinh trong bang danh gia (bang 21)
CONFIG_FULL = {"color": "Màu sắc", "shape": "Hình dạng", "texture": "Kết cấu", "deep": "Embedding MobileNetV2",
               "handcrafted(color+shape+texture)": "Màu + hình dạng + kết cấu",
               "combined(default)": "Cả 4 bộ, trọng số mặc định",
               "combined(equal)": "Cả 4 bộ, trọng số bằng nhau",
               "color+shape": "Màu + hình dạng", "deep+shape": "Embedding + hình dạng",
               "deep+color+shape": "Embedding + màu + hình dạng"}

# Vi du bieu do muc xam cua bai giang [1, bai 11, tr. 10]: 3 anh xam 8x8, 3 bit (8 muc)
LECTURE_H = {"H1": [8, 8, 8, 8, 8, 8, 8, 8], "H2": [6, 6, 8, 8, 10, 10, 7, 9], "H3": [10, 10, 2, 2, 10, 10, 10, 10]}

SET_VI = {"color": "màu sắc", "shape": "hình dạng", "texture": "kết cấu", "deep": "embedding"}
HUE_NAMES = ["đỏ – cam", "vàng – lục vàng", "lục", "lục – lơ", "lơ – lam", "lam", "tím", "hồng – đỏ"]  # 45°/o
LEVEL3 = ["thấp", "vừa", "cao"]


def query_seconds(ctx: dict) -> tuple[float, float, float]:
    """(nhanh nhat, cham nhat, ti le thoi gian tach nen) cua mot truy van hoan chinh tren cac anh truy van thu da luu."""
    tms = [ctx["example_json"][e["stem"]]["timing_ms"] for e in ctx["examples"]]
    totals = [t["total"] / 1000 for t in tms]
    seg_share = sum(t["remove_background"] for t in tms) / sum(t["total"] for t in tms)
    return min(totals), max(totals), seg_share


def _bin_name(j: int) -> str:
    """O mau j = 9h + 3s + v cua bieu do HSV 8x3x3 -> mo ta bang chu."""
    h, s, v = j // 9, (j // 3) % 3, j % 3
    return f"{j} (H {HUE_NAMES[h]}, S {LEVEL3[s]}, V {LEVEL3[v]})"


# ---- 4a ---------------------------------------------------------------------------------
def sec_architecture(r: Report, ctx: dict):
    k = ctx["eval"]["k"]
    r.h(2, "4.1. Sơ đồ khối, chức năng các khối và quy trình thực hiện (yêu cầu 4a)")
    r.p("Hệ thống được thiết kế theo mô hình truy vấn ảnh dựa trên nội dung hai giai đoạn của bài giảng "
        "[1, bài 1, tr. 24]. Giai đoạn ngoại tuyến (mục 3) đưa ảnh vào CSDL và dựng chỉ mục. Giai đoạn "
        f"trực tuyến nhận một ảnh cây mới và trả về {k} ảnh giống nhất. Hai giai đoạn dùng chung khối tiền xử lý, "
        "tách nền và trích rút, nên vector truy vấn được so sánh trong đúng không gian của vector CSDL.")
    r.figure(FIG / "04_block_diagram.png", "Sơ đồ khối hệ thống: giai đoạn ngoại tuyến (trên) và trực tuyến (dưới)",
             17)
    r.table(["Khối", "Chức năng", "Dữ liệu vào", "Dữ liệu ra"], [
        ["1. Thu thập ảnh", "Duyệt category Commons, lọc theo quy tắc, tải ảnh, ghi siêu dữ liệu",
         "Danh sách category", "Ảnh thô + raw_manifest.csv"],
        ["2. Tiền xử lý", "Xoay EXIF, RGB, 512×512, khử trùng lặp pHash, áp danh sách kiểm duyệt", "Ảnh thô",
         "Ảnh 512×512 + manifest.csv"],
        ["3. Tách nền", "SegFormer (lớp tree) + lọc hình thái, dự phòng GrabCut; ghép cây lên nền trắng",
         "Ảnh RGB 512×512", "Ảnh đã tách nền, mặt nạ M"],
        ["4. Trích rút", "Tính 4 bộ đặc trưng", "Ảnh đã tách nền + M", "4 vector: " + ", ".join(
            f"{f['set_name']} ({f['dim']})" for f in ctx["feature_sets"])],
        ["5. CSDL SQLite", "Lưu siêu dữ liệu và vector", "Bản ghi ảnh + vector", "Bảng images, features, "
                                                                              "feature_sets"],
        ["6. Chuẩn hoá & chỉ mục", "mean/std/scale; PCA + cây k-d, cây R, cây tứ phân; K-means",
         "Ma trận đặc trưng", "feature_stats, indexes, image_clusters"],
        ["Q1. Tiền xử lý + tách nền", "Như khối 2–3 cho ảnh mới (mọi kích thước)", "Ảnh truy vấn",
         "Ảnh 512×512 đã tách nền + M"],
        ["Q2. Trích rút", "Như khối 4", "Ảnh + M", "Vector q_s của từng bộ"],
        ["Q3. Chọn ứng viên", "linear: toàn bộ; cây k-d/R/tứ phân: láng giềng trên PCA; K-means: ≥ 2 cụm gần "
                              "nhất; lọc siêu dữ liệu nếu có", "q, chỉ mục", "Tập ứng viên"],
        ["Q4. Tính khoảng cách", "d_s (L1/L2/cosine), d̃_s = d_s/scale_s, D = Σ w_s·d̃_s",
         "q, vector ứng viên, thống kê, trọng số", "d_s, d̃_s, D của từng ứng viên"],
        ["Q5. Xếp hạng", f"sim = 1/(1+D), sắp giảm dần, lấy top-{k}, ghi query_log", "D của ứng viên",
         f"{k} ảnh giống nhất + giá trị trung gian"],
    ], widths=[3.0, 4.8, 3.6, 4.6], caption="Chức năng và dữ liệu vào/ra của từng khối", size=9)
    r.p("Bảng dưới đây ánh xạ các khối của hệ thống vào năm khối của sơ đồ tra cứu dữ liệu đa phương tiện trong bài giảng "
        "[1, bài 1, tr. 26–27]:")
    r.table(["Khối theo bài giảng", "Khối của hệ thống", "Luồng dữ liệu (theo bài giảng)"], [
        ["1. Insert into the database", "1–3, 5: thu thập, tiền xử lý, tách nền, ghi SQLite",
         "MM-Objects + relational data → MM-Database"],
        ["2. Extraction of features", "4, 6: trích rút, thống kê chuẩn hoá, chỉ mục đặc trưng (Feature index)",
         "Raw data → Feature values"],
        ["3. Query preparation", "Q1, Q2: chuẩn hoá, phân đoạn (tách nền), trích rút; chọn chiến lược tìm kiếm",
         "Query → Query plan & feature values"],
        ["4. Similarity computation & query processing", "Q3, Q4: chọn ứng viên qua chỉ mục, lọc siêu dữ "
         "liệu, tính D", "Feature values + raw & relational data → Result data"],
        ["5. Result preparation", "Q5: xếp hạng top-5, ảnh thu nhỏ, bảng giá trị trung gian", "Result data → Result"],
        ["Relevance feedback", "Đánh dấu R/N trên kết quả, cập nhật vector truy vấn (mục 4.4)",
         "Result preparation → Query preparation"],
    ], widths=[4.4, 6.6, 5.0], caption="Đối chiếu sơ đồ khối của hệ thống với sơ đồ trong bài giảng", size=9.5)
    r.h(3, "Quy trình thực hiện một truy vấn")
    r.numbered([
        f"Người dùng đưa vào một ảnh cây mới (tải lên giao diện web hoặc đường dẫn dòng lệnh), chọn chiến lược "
        f"tìm kiếm, số kết quả K (mặc định {k}) và trọng số các bộ.",
        "Ảnh được chuẩn hoá về 512×512 và tách nền giống hệt ảnh trong CSDL.",
        "Trích rút 4 vector đặc trưng bằng chính các hàm đã dùng khi xây CSDL.",
        "Nạp ma trận đặc trưng và thống kê từ SQLite (một lần khi khởi động), chọn tập ứng viên.",
        "Với mỗi ứng viên, tính khoảng cách từng bộ, chuẩn hoá, kết hợp theo trọng số thành D.",
        f"Sắp xếp theo sim = 1/(1+D) giảm dần, trả về {k} ảnh đầu cùng bảng giá trị trung gian, ghi nhật ký.",
    ])


# ---- 4b ---------------------------------------------------------------------------------
def _feature_values(r: Report, e: dict, q: dict):
    F = q["query"]["features"]
    b, s, t = F["color"]["blocks"], F["shape"]["blocks"], F["texture"]["blocks"]
    rows = [["Màu: hsv_fg (12 ô đầu / 72)", "; ".join(f"{vn(x, 3)}" for x in b["hsv_fg"][:12])],
            ["Màu: moments (mean H,S,V; std H,S,V; skew H,S,V)", "; ".join(f"{vn(x, 3)}" for x in b["moments"])],
            ["Hình dạng: region (area, h/w, extent, solidity, ecc, major, minor, orient, dx, dy)",
             "; ".join(f"{vn(x, 3)}" for x in s["region"])],
            ["Hình dạng: hu (7 moment, log)", "; ".join(f"{vn(x, 2)}" for x in s["hu"])],
            ["Hình dạng: grid 8×8 (64 bit, trái → phải, trên → dưới)",
             " ".join("".join("1" if x > 0.5 else "0" for x in s["grid"][i:i + 8]) for i in range(0, 64, 8))],
            ["Hình dạng: profile (16 dải, ngọn → gốc)", "; ".join(f"{vn(x, 2)}" for x in s["profile"])],
            ["Kết cấu: glcm (contrast, dissim, homog, energy, corr × d = 1, 3)",
             "; ".join(f"{vn(x, 3)}" for x in t["glcm"])],
            ["Kết cấu: tamura (coarseness, contrast, directionality)", "; ".join(f"{vn(x, 3)}" for x in t["tamura"])],
            ["Embedding: 8 chiều đầu / 1280", "; ".join(f"{vn(x, 4)}" for x in F["deep"]["blocks"]["mobilenetv2_gap"][:8])]]
    r.table(["Đặc trưng (khối)", "Giá trị"], rows, widths=[5.5, 10.5],
            caption=f"Một số giá trị đặc trưng của ảnh truy vấn {e['query']}", size=9)


def _ranking_table(r: Report, q: dict, k: int, title: str):
    sets = q["sets"]
    body = [[str(x["rank"]), x["filename"], x["genus"] or "—"] + [f"{vn(x['per_set'][s]['norm'], 3)}" for s in sets]
            + [f"{vn(x['distance'], 3)}", f"{vn(x['similarity'], 3)}"] for x in q["results"]]
    r.table(["Hạng", "Ảnh", "Chi"] + [f"d̃ {s}" for s in sets] + ["D", "sim"], body, caption=title, size=9.5,
            align_center_cols=set(range(3, 5 + len(sets))))


def _worked(r: Report, e: dict, q: dict):
    w = worked_example(q, 1)
    res, S = w["result"], w["sets"]
    r.h(3, f"Tính độ tương đồng từng bước: {e['query']} so với {res['filename']} (hạng 1)")
    r.p("Vector của ảnh kết quả được đọc từ CSDL, vector của ảnh truy vấn lấy từ kết quả truy vấn đã lưu "
        "(results/query_examples). Các giá trị dưới đây được tính lại độc lập theo công thức ở mục 3.4 và khớp với "
        "kết quả hệ thống trả về (sai lệch < 10⁻³).")
    c = S["color"]
    r.p(f"Bước 1 – Màu sắc, độ đo L1: d_color = Σ|q_j − x_j| trên cả {sum(1 for _ in c['blocks'])} khối. Tám ô "
        "hsv_fg có chênh lệch lớn nhất:")
    r.table(["Ô màu j", "q_j", "x_j", "|q_j − x_j|"],
            [[_bin_name(j), f"{vn(a, 4)}", f"{vn(b, 4)}", f"{vn(d, 4)}"] for j, a, b, d in c["bins"]],
            widths=[7.0, 3.0, 3.0, 3.0], caption="Chênh lệch biểu đồ màu hsv_fg (8 ô lớn nhất)", size=9.5,
            align_center_cols={1, 2, 3})
    r.p("Tổng theo khối: " + "; ".join(f"{n} = {vn(v, 4)}" for n, v in c["blocks"]) + f" → d_color = {vn(c['raw'], 4)}. "
        "Khối hsv_grid đóng góp nhiều nhất vì nó so 9 biểu đồ của 9 vùng (tổng mỗi vùng bằng 1), nên phản ánh cả "
        "việc màu nằm ở đâu trên tán.")
    for step, s in ((2, "shape"), (3, "texture")):
        v = S[s]
        r.p(f"Bước {step} – {SET_VI[s].capitalize()}, độ đo L2 trên z-score: mỗi chiều chuẩn hoá x' = (x − μ)/σ "
            "rồi d = √Σ(q'_j − x'_j)². Tổng bình phương theo khối: "
            + "; ".join(f"{n} = {vn(val, 3)}" for n, val in v["blocks"])
            + f" → d_{s} = √{vn(sum(val for _, val in v['blocks']), 3)} = {vn(v['raw'], 4)}.")
    d = S["deep"]
    r.p(f"Bước 4 – Embedding, độ đo cosine: hai vector đã chuẩn hoá (‖q‖ = {vn(d['nq'], 3)}, ‖x‖ = {vn(d['nx'], 3)}), "
        f"q·x = {vn(d['dot'], 4)} → d_deep = 1 − cos(q, x) = {vn(d['raw'], 4)}.")
    r.p("Bước 5 – Chuẩn hoá theo scale, nhân trọng số và cộng:")
    r.table(["Bộ", "Độ đo", "d_s (thô)", "scale_s", "d̃_s = d_s/scale_s", "w_s", "w_s·d̃_s"],
            [[s, v["metric"], f"{vn(v['raw'], 4)}", f"{vn(v['scale'], 4)}", f"{vn(v['norm'], 4)}", f"{vn(v['weight'], 2)}",
              f"{vn(v['contrib'], 4)}"] for s, v in S.items()]
            + [["Tổng", "", "", "", "", "1,00", f"D = {vn(w['D'], 4)}"]],
            widths=[2.0, 1.8, 2.2, 2.0, 3.2, 1.6, 3.2], caption=f"Kết hợp khoảng cách cho ảnh {res['filename']}",
            size=9.5, align_center_cols={1, 2, 3, 4, 5, 6})
    best = min(S, key=lambda s: S[s]["norm"])
    r.p(f"Độ tương đồng sim = 1/(1 + D) = 1/(1 + {vn(w['D'], 4)}) = {vn(w['sim'], 4)}. Bộ {SET_VI[best]} cho d̃ nhỏ nhất "
        f"({vn(S[best]['norm'], 3)}), tức là bộ thấy hai ảnh giống nhau rõ nhất so với một cặp ảnh ngẫu nhiên (d̃ ≈ 1).")


def sec_intermediate(r: Report, ctx: dict):
    k = ctx["eval"]["k"]
    ex, ej = ctx["examples"], ctx["example_json"]
    r.h(2, "4.2. Minh hoạ kết quả trung gian của quá trình truy vấn (yêu cầu 4b)")
    r.p("Các ảnh truy vấn thử được tách riêng khi xây bộ dữ liệu, không nằm trong CSDL. Mỗi ví dụ dưới đây được "
        "sinh bằng scripts/make_figures.py và lưu đầy đủ giá trị trung gian trong results/query_examples/.")
    _lecture_check(r)
    e = ex[1]
    q = ej[e["stem"]]
    r.h(3, f"Ví dụ 1: ảnh {e['query']} (chi thật {e['genus']}), quét tuyến tính")
    r.p(f"Sau tách nền, vùng cây chiếm {pct(q['query']['mask_coverage'])} diện tích ảnh. Giá trị đặc trưng trích "
        "rút được:")
    _feature_values(r, e, q)
    r.figure(FIG / f"12_{e['stem']}_features.png", f"Biểu diễn trực quan các đặc trưng của ảnh {e['query']}", 17)
    _ranking_table(r, q, k, f"Khoảng cách chuẩn hoá từng bộ, D và độ tương đồng của top-{k} cho {e['query']}")
    r.figure(FIG / f"12_{e['stem']}_result.png", f"Top-{k} cho ảnh {e['query']} và đóng góp của từng bộ đặc trưng", 17)
    _worked(r, e, q)
    tm = q["timing_ms"]
    r.p("Thời gian xử lý truy vấn (ms): " + "; ".join(f"{a} = {vn(b, 1)}" for a, b in tm.items()) + ".")
    _same_tree_note(r, ctx, e, q)
    e = ex[0]
    q = ej[e["stem"]]
    r.h(3, f"Ví dụ 2: ảnh {e['query']} (chi thật {e['genus']}), một truy vấn chưa tốt")
    _ranking_table(r, q, k, f"Top-{k} cho {e['query']}")
    r.figure(FIG / f"11_{e['stem']}_result.png", f"Top-{k} cho ảnh {e['query']}", 17)
    qm = _query_meta(ctx, e["query"])
    ow, oh = int(qm["orig_width"]), int(qm["orig_height"])
    r.p(f"Không ảnh nào trong top-{k} cùng chi {e['genus']}. Có hai nguyên nhân. Thứ nhất, bản thân ảnh truy vấn "
        f"chưa tốt: ảnh gốc là ảnh dọc {ow}×{oh} điểm ảnh, khi cắt vuông ở giữa để chuẩn hoá về "
        f"{config.IMAGE_SIZE}×{config.IMAGE_SIZE} thì mất {pct((oh - ow) / oh, 0)} chiều cao, phần ngọn tán bị cắt "
        "(xem ảnh truy vấn trong hình), nên đặc trưng hình dạng (lưới 8×8, profile theo chiều cao) mô tả một tán bị "
        "cụt chứ không phải dáng cây thật. Thứ hai, kết quả là các cây lá rộng có tán tròn, màu lục tương tự; bạch "
        "dương chỉ khác rõ ở thân trắng, mà thân chỉ chiếm phần nhỏ diện tích nên đóng góp ít vào biểu đồ màu và kết "
        "cấu. Đây đúng là trường hợp bài giảng nêu: so sánh màu “có thể không tốt lắm” khi hai đối tượng khác nhau có "
        "màu giống nhau [1, bài 2, tr. 18], và “nhiều thông tin nội dung của ảnh sẽ bị mất nếu chỉ sử dụng thuộc "
        "tính bậc thấp để mô tả” [1, bài 2, tr. 16]. Ví dụ này cũng cho thấy cần giữ toàn bộ cây khi chuẩn hoá ảnh "
        "(thêm viền thay vì cắt) cho ảnh dọc.")
    for i, e in enumerate(ex[2:4], start=3):
        q = ej[e["stem"]]
        info = q["index_info"]
        bvi = BACKEND_VI[e["backend"]]
        r.h(3, f"Ví dụ {i}: ảnh {e['query']} (chi thật {e['genus']}), dùng chỉ mục {bvi}")
        if e["backend"] == "kdtree":
            r.p(f"Cây k-d trên {info['pca_dim']} thành phần PCA trả về {q['n_candidates']}/{q['n_database']} ứng "
                f"viên trong {vn(q['timing_ms']['candidates'], 2)} ms; khoảng cách PCA của 5 ứng viên gần nhất: "
                + "; ".join(f"{vn(x, 3)}" for x in info["tree_dist"][:5]) + ". Các ứng viên sau đó được xếp hạng lại "
                "bằng D.")
        else:
            cd = sorted(info["centroid_dist"].items(), key=lambda kv: kv[1])
            r.p("Khoảng cách từ vector truy vấn tới các tâm cụm: " + "; ".join(f"cụm {c} = {vn(v, 3)}" for c, v in cd)
                + f". Hệ thống quét các cụm {info['clusters_used']} ({q['n_candidates']}/{q['n_database']} ảnh) "
                "rồi xếp hạng chính xác.")
        _ranking_table(r, q, k, f"Top-{k} cho {e['query']} (chỉ mục {bvi})")
        r.figure(FIG / f"1{i}_{e['stem']}_result.png", f"Top-{k} cho ảnh {e['query']} (chỉ mục {bvi})", 17)


def _query_meta(ctx: dict, filename: str) -> dict:
    return next(x for x in ctx["queries"] if x["filename"] == filename)


def _same_tree_note(r: Report, ctx: dict, e: dict, q: dict):
    """Canh bao khi anh hang 1 cung tac gia voi anh truy van (rat co the la cung mot cay)."""
    qm = _query_meta(ctx, e["query"])
    top = q["results"][0]["filename"]
    im = next(x for x in ctx["images"] if x["filename"] == top)
    if not qm.get("author") or qm["author"] != im.get("author"):
        return
    t_q, t_x = qm["source_title"].removeprefix("File:"), im["source_title"].removeprefix("File:")
    r.p(f"Lưu ý khi đọc ví dụ này: ảnh hạng 1 ({top}) và ảnh truy vấn {e['query']} có cùng tác giả ({qm['author']}), "
        f"tên tệp nguồn liên tiếp (“{t_q}” và “{t_x}”) và cùng ngày chụp, nên gần như chắc chắn là hai ảnh của cùng "
        "một cây chụp từ góc khác. Ảnh truy vấn này tuy không nằm trong CSDL nhưng không phải là “một cây mới” theo "
        "đúng nghĩa đề bài: kết quả hạng 1 chỉ cho thấy hệ thống nhận lại được cùng một cây, chưa chứng minh khả năng "
        "nhận diện chi. Các hạng 2–5 (khác chi) phản ánh đúng hơn chất lượng với một cây mới; ảnh hưởng của hiện tượng "
        "này lên số liệu được định lượng ở mục 4.3.")


def _lecture_check(r: Report):
    """Chay ham distance() cua he thong tren vi du H1/H2/H3 cua bai giang de kiem chung cai dat."""
    H = {k: np.asarray(v, np.float32) for k, v in LECTURE_H.items()}
    pairs = [("H1", "H2"), ("H1", "H3"), ("H2", "H3")]
    rows = [[f"{a} – {b}"] + [f"{vn(distance(m, H[a], H[b][None])[0], 3)}" for m in ("l1", "l2")] for a, b in pairs]
    best = min(pairs, key=lambda ab: distance("l2", H[ab[0]], H[ab[1]][None])[0])
    r.h(3, "Kiểm chứng hàm khoảng cách bằng ví dụ của bài giảng")
    r.p("Bài giảng cho ba ảnh xám 8×8 mã hoá 3 bit: H1 = [8, 8, 8, 8, 8, 8, 8, 8], H2 = [6, 6, 8, 8, 10, 10, 7, 9], "
        "H3 = [10, 10, 2, 2, 10, 10, 10, 10] và hỏi hai ảnh nào gần nhau nhất theo L2 [1, bài 11, tr. 10]. Chạy "
        "chính hàm distance() của hệ thống (src/treedb/index.py) trên ba biểu đồ này:")
    r.table(["Cặp ảnh", "L1", "L2"], rows, widths=[4.0, 3.0, 3.0], caption="Khoảng cách giữa các biểu đồ trong ví dụ "
            "của bài giảng, tính bằng mã nguồn của hệ thống", size=10.5, align_center_cols={1, 2})
    r.p(f"Theo cả L1 và L2, {best[0]} và {best[1]} gần nhau nhất. Tính tay cho cặp H1 – H2: hiệu từng ô là "
        "2, 2, 0, 0, 2, 2, 1, 1 nên L1 = 10 và L2 = √(4·4 + 2·1) = √18 ≈ 4,243, khớp với kết quả của hàm.")


# ---- 4c ---------------------------------------------------------------------------------
def sec_evaluation(r: Report, ctx: dict):
    ev = ctx["eval"]
    k, fs, be = ev["k"], ev["feature_sets"], ev["backends"]
    rb = ev["random_baseline"]
    r.h(2, "4.3. Đánh giá kết quả (yêu cầu 4c)")
    r.h(3, "Phương pháp")
    r.p("Theo bài giảng, hệ thống được đánh giá trên hai mặt [1, bài 1, tr. 44–45]: sự hiệu quả về kết quả "
        "(effectiveness) và độ hiệu quả về tài nguyên (efficiency: thời gian phản hồi). Đánh giá là ngoại tuyến, dùng "
        "các truy vấn cố định và nhãn liên quan [1, bài 1, tr. 51], theo cách leave-one-out: lần lượt lấy từng ảnh "
        f"có nhãn thuộc các chi có ≥ 5 ảnh làm truy vấn ({ev['n_queries']} truy vấn; "
        + ", ".join(f"{g} {c}" for g, c in ev["genera"].items())
        + f"), tìm top-{k} trong {ev['n_database'] - 1} ảnh còn lại. Một ảnh kết quả là liên quan khi cùng chi với "
        "ảnh truy vấn. Với mỗi truy vấn: ca = số ảnh liên quan trong top-5, fa = 5 − ca, fd = số ảnh liên quan "
        "không được trả về, cd = phần còn lại của CSDL [1, bài 1, tr. 47–48]; tỉ lệ đúng P@5 = ca/(ca + fa) = ca/5 "
        "và độ phủ R@5 = ca/(ca + fd) [1, bài 1, tr. 49]. Nhóm dùng thêm P@1 và mAP@5 (mở rộng, mục 2.6) để đánh "
        f"giá thứ tự xếp hạng, và P@{k} theo nhóm hình thái (lá rộng / lá kim). Đường cơ sở ngẫu nhiên: P@{k} = "
        f"{f3(rb['p_at_k'])} theo chi, {f3(rb['group_p_at_k'])} theo nhóm.")
    _quality_matrix(r, ev)
    r.p(f"Cột “P@{k} khác tác giả” trả lời câu hỏi: hệ thống có nhận ra chi của một cây mới hay chỉ nhận lại cùng "
        "một cây? Bộ dữ liệu có nhiều ảnh do cùng một tác giả chụp (thường là cùng một cây, cùng ngày); khi truy vấn "
        "bằng một ảnh như vậy, ảnh “anh em” của nó nằm sẵn trong CSDL và rất dễ lên hạng đầu. Cột này tính lại P@"
        f"{k} sau khi loại khỏi tập tìm kiếm mọi ảnh cùng tác giả với ảnh truy vấn.")
    rows = [[CONFIG_FULL.get(n, n), f3(v["p_at_k"]), f3(v["p_at_k_other_author"]), f3(v["p_at_1"]),
             f3(v["ap_at_k"]), f3(v["group_p_at_k"]), f"{vn(v['ms_per_query'], 1)}"] for n, v in fs.items()]
    rows.append(["(ngẫu nhiên)", f3(rb["p_at_k"]), f3(rb["p_at_k_other_author"]), "—", "—",
                 f3(rb["group_p_at_k"]), "—"])
    r.table(["Cấu hình đặc trưng", f"P@{k} chi", f"P@{k} khác tác giả", "P@1", f"mAP@{k}", f"P@{k} nhóm",
             "ms/truy vấn"], rows,
            widths=[4.6, 1.7, 2.0, 1.6, 1.8, 1.9, 2.0], caption="Độ chính xác theo bộ đặc trưng và cách kết hợp (quét "
            "tuyến tính)", size=9, align_center_cols={1, 2, 3, 4, 5, 6})
    comb = fs["combined(default)"]
    r.p(f"Có {ev['n_queries_with_same_author']}/{ev['n_queries']} truy vấn có ít nhất một ảnh cùng tác giả trong CSDL. "
        f"Khi loại các ảnh này, P@{k} của cấu hình mặc định giảm từ {f3(comb['p_at_k'])} xuống "
        f"{f3(comb['p_at_k_other_author'])}, tức khoảng một nửa độ chính xác ở cột đầu đến từ việc nhận lại cùng một "
        f"cây. Con số {f3(comb['p_at_k_other_author'])} (gấp {vn(comb['p_at_k_other_author'] / rb['p_at_k_other_author'], 1)} "
        f"lần đường cơ sở ngẫu nhiên tương ứng {f3(rb['p_at_k_other_author'])}) mới là ước lượng sát với tình huống "
        "của đề bài – tra cứu một cây chưa có trong CSDL. Thứ tự giữa các cấu hình gần như không đổi: cả 4 bộ vẫn tốt "
        "nhất, hình dạng riêng lẻ vẫn yếu nhất.")
    rows = [[BACKEND_VI[b][:1].upper() + BACKEND_VI[b][1:], f3(v["recall_vs_linear"]), f3(v["p_at_k"]), f3(v["ap_at_k"]),
             f"{vn(v['ms_per_query'], 2)}"] for b, v in be.items()]
    r.table(["Chiến lược", f"Recall@{k} so với quét tuyến tính", f"P@{k} chi", f"mAP@{k}", "ms/truy vấn"], rows,
            widths=[3, 4, 3, 3, 3], caption=f"So sánh các chỉ mục ({be['linear']['n_queries']} truy vấn, trọng số "
            "mặc định)", size=9.5, align_center_cols={1, 2, 3, 4})
    r.p(f"Bảng so sánh chỉ mục dùng một tập con {be['linear']['n_queries']} truy vấn chọn ngẫu nhiên (cố định hạt "
        f"giống) trong {ev['n_queries']} truy vấn, nên P@{k} của quét tuyến tính ở đây ({f3(be['linear']['p_at_k'])}) "
        f"khác đôi chút so với bảng trên ({f3(fs['combined(default)']['p_at_k'])}, tính trên toàn bộ "
        f"{ev['n_queries']} truy vấn). Cột Recall@{k} so sánh mỗi chỉ mục với quét tuyến tính trên cùng tập con này.")
    _index_recall(r, ev)
    r.figure(FIG / "07_evaluation.png", "Độ chính xác theo bộ đặc trưng (trái) và theo chỉ mục (phải)", 17)
    _holdout(r, ev)
    _filter_feedback(r, ctx)
    _remarks(r, ctx)


def _index_recall(r: Report, ev: dict):
    """Vi sao recall cua chi muc < 100%: tach rieng anh huong cua cay, PCA va kich thuoc tap ung vien."""
    ir, k = ev.get("index_recall"), ev["k"]
    if not ir:
        return
    r.p(f"Vì sao các chỉ mục không giữ được 100% kết quả của quét tuyến tính? Nhóm tách riêng từng nguyên nhân trên "
        f"{ir['n_queries']} truy vấn. (i) Bản thân cấu trúc cây không gây mất mát: cây k-d và cây R trả về đúng "
        f"{ir['pool']} láng giềng gần nhất trong không gian PCA như khi duyệt hết (tỉ lệ trùng khớp "
        f"{pct(ir['kdtree_exact'], 0)} và {pct(ir['rtree_exact'], 0)}), vì phép tìm kNN trên cây là chính xác. "
        f"(ii) Mất mát đến từ bước lọc ứng viên: chọn {ir['pool']} ứng viên gần nhất theo khoảng cách Euclid trên "
        f"{ir['pca_dim']} thành phần PCA rồi mới xếp hạng lại bằng D giữ được {pct(ir['recall_pca'])} top-{k}; "
        f"dùng toàn bộ vector embedding thay cho PCA tăng lên {pct(ir['recall_full_embedding'])}, phần còn lại là do "
        f"khoảng cách Euclid trên embedding chỉ xấp xỉ D (D còn gồm màu, hình dạng, kết cấu). (iii) Nới tập ứng viên "
        f"lên {ir['big_pool']} ảnh đưa recall lên {pct(ir['recall_pca_big_pool'])}, đổi lại phải tính D cho nhiều ảnh "
        "hơn. Như vậy độ phủ dưới 100% là cái giá của việc lọc trước bằng một khoảng cách xấp xỉ, không phải do cấu "
        "trúc cây.")


def _holdout(r: Report, ev: dict):
    """P@5 tren cac anh truy van thu nam ngoai CSDL."""
    h, k = ev.get("holdout"), ev["k"]
    if not h:
        return
    r.h(3, "Đánh giá trên ảnh truy vấn nằm ngoài CSDL")
    r.p(f"Ngoài leave-one-out, nhóm chạy cấu hình mặc định (quét tuyến tính) với {h['n_queries']} ảnh truy vấn thử – "
        "những ảnh được tách riêng khi xây bộ dữ liệu, không nằm trong CSDL – và tính P@5 theo chi. Ảnh kết quả chưa "
        "có nhãn chi được tính là không liên quan (cách tính chặt).")
    rows = [[q["filename"], q["genus"], str(q["n_genus_in_db"]), str(q["n_same_author_in_db"]), f3(q["p_at_k"]),
             f3(q["p_at_k_other_author"]), str(q["n_unlabeled"])] for q in h["queries"]]
    rows.append(["Trung bình (cả 10 ảnh)", "", "", "", f3(h["p_at_k"]), "", ""])
    rows.append([f"Trung bình ({h['n_genus_present']} ảnh có chi trong CSDL)", "", "", "", f3(h["p_at_k_present"]),
                 f3(h["p_at_k_other_author_present"]), ""])
    r.table(["Ảnh truy vấn", "Chi thật", "Ảnh cùng chi trong CSDL", "Ảnh cùng tác giả trong CSDL", f"P@{k}",
             f"P@{k} khác tác giả", "Kết quả chưa có nhãn"], rows,
            widths=[3.4, 2.0, 2.2, 2.2, 1.6, 2.2, 2.2],
            caption="Độ chính xác trên các ảnh truy vấn nằm ngoài CSDL (cấu hình mặc định)", size=9,
            align_center_cols={2, 3, 4, 5, 6})
    absent = [q for q in h["queries"] if q["n_genus_in_db"] == 0]
    note = (f"Ảnh {', '.join(q['filename'] for q in absent)} thuộc chi "
            f"{', '.join(q['genus'] for q in absent)} không có ảnh nào trong CSDL nên P@{k} bắt buộc bằng 0; ") if absent else ""
    r.p(f"{note}trên {h['n_genus_present']} ảnh còn lại, P@{k} = {f3(h['p_at_k_present'])}, và "
        f"{f3(h['p_at_k_other_author_present'])} khi loại ảnh cùng tác giả – cùng mức với kết quả leave-one-out ở "
        f"bảng trên, cho thấy số liệu leave-one-out không bị thổi phồng đáng kể ngoài hiện tượng cùng tác giả đã nêu. "
        f"Số mẫu chỉ {h['n_queries']} ảnh nên đây là ước lượng thô; thêm nữa nhiều kết quả chưa có nhãn chi (cột cuối) "
        "có thể thực ra đúng chi, nên con số thật có thể cao hơn.")


def _filter_feedback(r: Report, ctx: dict):
    ev = ctx["eval"]
    fb = ev.get("feedback", {})
    k = ev["k"]
    r.h(2, "4.4. Lọc theo siêu dữ liệu và phản hồi liên quan")
    r.p("Lọc theo siêu dữ liệu (kết hợp truy vấn quan hệ với truy vấn theo nội dung): người dùng có thể giới hạn "
        "kết quả theo chi, nhóm hình thái hoặc giấy phép – các thuộc tính lưu trong bảng images. Với quét tuyến "
        "tính, bộ lọc được áp lên toàn bộ CSDL trước khi tính khoảng cách; với các chỉ mục, tập ứng viên được nới "
        f"rộng gấp đôi cho tới khi có đủ {k} ảnh thoả điều kiện.")
    r.p("Phản hồi liên quan (bổ sung của nhóm): sau lượt truy vấn đầu, người dùng đánh dấu một số ảnh kết quả là "
        "liên quan (R) hoặc không liên quan (N); vector truy vấn của từng bộ đặc trưng được dịch chuyển theo công thức "
        "Rocchio q' = (α·q + β·tb(R) − γ·tb(N)) / (α + β − γ) với α = 1; β = 0,75; γ = 0,25 rồi truy vấn lại; phép "
        "chia cho tổng hệ số giữ q' cùng thang đo với các vector trong CSDL. Các khối biểu đồ màu được cắt giá trị âm "
        "về 0 và chuẩn hoá lại để vẫn là phân bố hợp lệ (src/treedb/feedback.py).")
    if not fb:
        return
    r.p(f"Mô phỏng trên {fb['n_queries']} truy vấn có nhãn (ảnh cùng chi trong top-{k} được coi là liên quan, khác "
        f"chi là không liên quan, một vòng phản hồi). Nếu tính P@{k} trên toàn bộ kết quả mới, P@{k} tăng từ "
        f"{f3(fb['p_at_k_before'])} lên {f3(fb['p_at_k_after'])}; tuy nhiên con số này tính cả các ảnh người dùng vừa "
        "đánh dấu là liên quan – chúng gần như chắc chắn quay lại kết quả mới nên phép so sánh có lợi cho phản hồi. "
        "Để công bằng, nhóm đánh giá thêm theo cách “tập còn lại” (residual collection): loại khỏi kết quả mới mọi ảnh "
        f"đã được người dùng nhìn thấy ở lượt đầu, so với hạng 6–10 của lượt đầu (cũng là các ảnh chưa được nhìn thấy). "
        f"Khi đó P@{k} tăng từ {f3(fb['p_at_k_before_residual'])} lên {f3(fb['p_at_k_after_residual'])} "
        f"(+{pct((fb['p_at_k_after_residual'] - fb['p_at_k_before_residual']) / fb['p_at_k_before_residual'], 0)} tương "
        "đối): phản hồi thực sự giúp tìm thêm ảnh đúng chi mới, nhưng mức cải thiện khiêm tốn hơn nhiều so với con số "
        "ban đầu.")


def _quality_matrix(r: Report, ev: dict):
    """Ma tran chat luong [1, bai 1, tr. 48] cong don tren moi truy van, cau hinh ket hop mac dinh."""
    k, q, n = ev["k"], ev["n_queries"], ev["n_database"]
    ca = round(ev["feature_sets"]["combined(default)"]["p_at_k"] * k * q)
    rel = sum(c * (c - 1) for c in ev["genera"].values())   # moi truy van co (so anh cung chi - 1) anh lien quan
    g_max, n_max = max(ev["genera"].items(), key=lambda kv: kv[1])
    fa, fd = k * q - ca, rel - ca
    cd = q * (n - 1) - ca - fa - fd
    r.table(["Cộng trên " + str(q) + " truy vấn", "Được trả về (top-5)", "Không được trả về"],
            [["Liên quan (cùng chi)", f"ca = {ca}", f"fd = {fd}"],
             ["Không liên quan", f"fa = {fa}", f"cd = {cd}"]],
            widths=[5.0, 5.5, 5.5], caption="Ma trận chất lượng của cấu hình kết hợp (top-5, cộng dồn mọi truy vấn)",
            size=10.5, align_center_cols={1, 2})
    r.p(f"Từ ma trận: P = ca/(ca + fa) = {ca}/{ca + fa} = {vn(ca / (ca + fa), 3)}; R = ca/(ca + fd) = {ca}/{rel} = "
        f"{vn(ca / rel, 3)}. Độ phủ thấp là tất yếu khi chỉ trả về 5 ảnh: chi {g_max} có {n_max} ảnh nên một truy vấn thuộc "
        f"chi này có {n_max - 1} ảnh liên quan và R@5 tối đa chỉ 5/{n_max - 1} ≈ {vn(5 / (n_max - 1), 3)}. Đúng như bài giảng nhận xét, “cả tỉ lệ đúng và độ phủ chỉ có ý "
        "nghĩa khi chúng được sử dụng đồng thời” [1, bài 1, tr. 50] và độ phủ khó ước lượng hơn tỉ lệ đúng "
        "[1, bài 1, tr. 51]; với hệ trả về top-5, tỉ lệ đúng phản ánh trực tiếp chất lượng người dùng nhìn thấy.")


def _remarks(r: Report, ctx: dict):
    ev = ctx["eval"]
    k, fs, be, rb = ev["k"], ev["feature_sets"], ev["backends"], ev["random_baseline"]
    comb, hc = fs["combined(default)"], fs["handcrafted(color+shape+texture)"]
    t_min, t_max, seg_share = query_seconds(ctx)
    n_labeled = sum(1 for im in ctx["images"] if im.get("genus"))
    r.h(2, "4.5. Nhận xét")
    r.bullets([
        f"Mọi bộ đặc trưng đều vượt đường cơ sở ngẫu nhiên P@{k} = {f3(rb['p_at_k'])}: màu sắc "
        f"{f3(fs['color']['p_at_k'])}, kết cấu {f3(fs['texture']['p_at_k'])}, hình dạng {f3(fs['shape']['p_at_k'])}, "
        f"embedding {f3(fs['deep']['p_at_k'])}. Giả thiết “nếu hai hình ảnh có mầu sắc giống nhau thì nội dung của "
        "chúng cũng giống nhau” [1, bài 2, tr. 16] chỉ đúng một phần: màu là bộ thủ công mạnh nhất nhưng một mình "
        "chưa đủ.",
        f"Kết hợp có lợi: ba bộ thủ công gộp lại đạt P@{k} = {f3(hc['p_at_k'])}, cao hơn từng bộ riêng; thêm "
        f"embedding đạt {f3(comb['p_at_k'])} (P@1 = {f3(comb['p_at_1'])}, mAP@{k} = {f3(comb['ap_at_k'])}), gấp "
        f"{vn(comb['p_at_k'] / rb['p_at_k'], 1)} lần ngẫu nhiên; khi loại ảnh cùng tác giả còn "
        f"{f3(comb['p_at_k_other_author'])}, vẫn gấp {vn(comb['p_at_k_other_author'] / rb['p_at_k_other_author'], 1)} "
        f"lần ngẫu nhiên. Theo nhóm lá rộng/lá kim đạt {f3(comb['group_p_at_k'])}. Trọng số bằng nhau cho kết quả gần "
        f"như trọng số mặc định ({f3(fs['combined(equal)']['p_at_k'])} so với {f3(comb['p_at_k'])}), tức hệ thống "
        "không nhạy với lựa chọn trọng số cụ thể.",
        f"Hình dạng yếu nhất khi dùng riêng ({f3(fs['shape']['p_at_k'])}) vì một chi có nhiều dáng (tuổi, cắt tỉa) "
        "và hình bao chỉ là hình chiếu 2D, nhưng vẫn bổ sung thông tin khi kết hợp.",
        f"Cây k-d giữ {pct(be['kdtree']['recall_vs_linear'])} kết quả của quét tuyến tính với thời gian xếp hạng "
        f"giảm khoảng {vn(be['linear']['ms_per_query'] / be['kdtree']['ms_per_query'], 0)} lần; K-means giữ "
        f"{pct(be['kmeans']['recall_vs_linear'])}. Cây R ({pct(be['rtree']['recall_vs_linear'])}) và cây tứ phân "
        f"({pct(be['quadtree']['recall_vs_linear'])}) kém hơn vì chỉ làm việc trên "
        f"{ctx['index_meta']['rtree']['pca_dim']} và 2 chiều PCA: chúng hợp với dữ liệu ít chiều hơn là vector "
        "hàng trăm chiều, đúng như bài giảng lưu ý cây R hợp với dữ liệu “có ít thuộc tính (thường tối đa 10 thuộc "
        "tính)” [1, bài 7, tr. 50] và cây tứ phân tốn dung lượng khi nhiều chiều [1, bài 7, tr. 48]. Như đã phân "
        "tích ở mục 4.3, phép tìm trên cây là chính xác; độ phủ dưới 100% đến từ việc giảm chiều bằng PCA và việc "
        f"chỉ lấy {ev['index_recall']['pool'] if ev.get('index_recall') else 60} ứng viên theo một khoảng cách xấp xỉ "
        "D, nên có thể đánh đổi tốc độ lấy độ phủ bằng cách tăng số chiều PCA hoặc số ứng viên.",
        f"Với {ev['n_database']} ảnh, quét tuyến tính chỉ mất ~{vn(be['linear']['ms_per_query'], 0)} ms nên là chế độ "
        f"mặc định. Một truy vấn hoàn chỉnh với ảnh mới mất {vn(t_min, 1)}–{vn(t_max, 1)} giây trên CPU (đo trên "
        f"{len(ctx['examples'])} ảnh truy vấn thử ở mục 4.2), trong đó riêng bước tách nền chiếm khoảng "
        f"{vn(100 * seg_share, 0)}%; phần còn lại chủ yếu là trích rút đặc trưng.",
        "Hạn chế của hệ thống: nhãn chi được suy tự động từ category nguồn nên có thể sai; tách nền đôi khi gộp hàng "
        "cây phía sau vào vùng cây; một số ảnh trong CSDL có tán chạm mép khung hình hoặc cây chiếm diện tích nhỏ; "
        "đặc trưng thủ công nhạy với ánh sáng và mùa; mạng MobileNetV2 không được huấn luyện riêng cho cây. Khoảng "
        "cách ngữ nghĩa vẫn còn ở mức truyền đạt (mục 2.3); theo bài giảng, siêu dữ liệu, đặc trưng hoá và cơ chế phản "
        "hồi là các công cụ thu hẹp khoảng cách này [1, bài 1, tr. 29], và phản hồi liên quan đã tăng P@5 trên tập "
        "ảnh chưa xem ở mục 4.4.",
        f"Hạn chế của phép đánh giá: số liệu leave-one-out chỉ dùng {ev['n_queries']} ảnh thuộc các chi có ≥ 5 ảnh "
        f"({n_labeled}/{ev['n_database']} ảnh có nhãn chi), nhãn chi có thể sai. Nhiều ảnh cùng tác giả (thường cùng "
        f"một cây) làm P@{k} cao gần gấp đôi so với khi tra cứu cây mới ({f3(comb['p_at_k'])} so với "
        f"{f3(comb['p_at_k_other_author'])}); cả hai con số đều được báo cáo. Tập ảnh truy vấn ngoài CSDL chỉ có "
        f"{ev['holdout']['n_queries'] if ev.get('holdout') else 10} ảnh nên mới cho ước lượng thô; buổi demo sẽ bổ sung "
        "ảnh cây chụp thực tế.",
    ])


def sec_content4(r: Report, ctx: dict):
    r.h(1, "4. Hệ thống tìm kiếm ảnh tương đồng (Nội dung 4)")
    sec_architecture(r, ctx)
    sec_intermediate(r, ctx)
    sec_evaluation(r, ctx)
