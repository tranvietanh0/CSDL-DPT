"""Dựng các mục phân tích định lượng từ results/feature_analysis.json cho Báo cáo 1 và báo cáo tổng hợp."""
# Trình bày khác biệt giữa các chi và giá trị thông tin của từng khối.
# Dùng bộ ba ảnh A, B, C để minh họa các phép đo.
from __future__ import annotations

from docx_helpers import Report
from report_refs import REF
from treedb import config

FIG = config.FIG_DIR
METRIC_VI = {"l1": "L1", "l2": "L2", "cosine": "cosine"}
SET_VI = {"color": "Màu sắc", "shape": "Hình dạng", "texture": "Kết cấu / bố cục", "deep": "Embedding sâu"}
BLOCK_VI = {
    "hsv_global": "biểu đồ HSV toàn ảnh", "hsv_grid": "biểu đồ HSV theo lưới 3×3", "hsv_fg": "biểu đồ HSV vùng cây",
    "hsv_bg": "biểu đồ HSV nền", "hsv_cum": "biểu đồ HSV luỹ tích", "pwh": "biểu đồ theo trọng số PWH", "moments": "moment màu", "region": "thước đo vùng", "hu": "moment Hu",
    "grid": "lưới nhị phân 8×8", "fourier": "hệ số Fourier đường bao", "profile": "profile bề rộng",
    "glcm": "GLCM", "lbp": "LBP", "edge": "hướng cạnh + mật độ cạnh", "tamura": "Tamura", "dct": "DCT tần số thấp",
    "mobilenetv2_gap": "MobileNetV2 GAP",
}


def _f(x: float, n: int = 3) -> str:
    return f"{x:.{n}f}".replace(".", ",")


def sec_quant_dataset(r: Report, fa: dict, num: str):
    """Trình bày điểm giống và khác theo chi và theo nhóm lá rộng, lá kim."""
    r.h(2, f"{num}. Định lượng điểm giống và khác nhau theo chi cây")
    keys = fa["key_features"]
    genera = list(fa["genera"])
    r.p(f"Để kiểm chứng các nhận xét ở trên bằng số liệu, nhóm thống kê trung bình một số thuộc tính bậc thấp "
        f"trên {fa['n_labeled']} ảnh có nhãn chi thuộc {len(genera)} chi có từ 9 ảnh trở lên. Các thuộc tính này "
        f"được tính trên mặt nạ vùng cây (trừ khi ghi khác); sắc độ H tính theo độ (0–360°), S và V trong [0, 1].")
    head = ["Chi", "Số ảnh"] + ["Diện tích", "Cao/rộng", "Solidity", "Tâm sai", "H (°)", "S", "V", "Mật độ cạnh"]
    pick = keys[:8]
    rows = []
    for g in genera + ["__all__"]:
        v = fa["per_genus"][g]
        rows.append([g if g != "__all__" else "Toàn bộ CSDL", str(v["n"])]
                    + [_f(v[k][0], 0 if k.startswith("Sắc độ H") else 2) for k in pick])
    r.table(head, rows, widths=[2.3, 1.3, 1.6, 1.6, 1.6, 1.5, 1.4, 1.3, 1.3, 1.9],
            caption="Trung bình một số thuộc tính của vùng cây theo chi", size=9, align_center_cols=set(range(1, 10)))
    pg = fa["per_genus"]
    asp = {g: pg[g]["Tỉ lệ cao/rộng (HCN cơ bản)"][0] for g in genera}
    hue = {g: pg[g]["Sắc độ H trung bình vùng cây (°)"][0] for g in genera}
    sol = {g: pg[g]["Solidity (độ đặc tán)"][0] for g in genera}
    tall, wide = max(asp, key=asp.get), min(asp, key=asp.get)
    r.bullets([
        ("Khác biệt về dáng: ", f"tỉ lệ cao/rộng trung bình cao nhất ở {tall} ({_f(asp[tall], 2)}) và thấp nhất ở "
                                f"{wide} ({_f(asp[wide], 2)}); solidity (độ đặc của tán) cao nhất ở "
                                f"{max(sol, key=sol.get)} ({_f(max(sol.values()), 2)}), thấp nhất ở "
                                f"{min(sol, key=sol.get)} ({_f(min(sol.values()), 2)})."),
        ("Khác biệt về màu: ", f"sắc độ trung bình vùng cây dao động từ {_f(min(hue.values()), 0)}° "
                               f"({min(hue, key=hue.get)}) đến {_f(max(hue.values()), 0)}° ({max(hue, key=hue.get)}), "
                               "tức từ vàng lục (lá vàng, cây trụi lá lộ cành nâu) đến lục lam (lá kim, lá xanh đậm)."),
        ("Giống nhau trong cùng chi nhưng chồng lấn giữa các chi: ", f"khoảng tứ phân vị của từng chi (Hình {r.fig_no + 1}) "
                                                                    "khá rộng và chồng lấn nhiều giữa các chi, nên "
                                                                    "không một thuộc tính đơn lẻ nào đủ để phân biệt "
                                                                    "chi: cần kết hợp nhiều bộ đặc trưng."),
    ])
    gr = fa["groups"]
    rows = [[k, _f(gr["broadleaf"][k][0], 3), _f(gr["conifer"][k][0], 3)] for k in keys]
    r.table(["Thuộc tính", f"Lá rộng (n={gr['broadleaf']['n']})", f"Lá kim (n={gr['conifer']['n']})"], rows,
            widths=[7, 4, 4], caption="So sánh trung bình giữa nhóm lá rộng và lá kim", size=9.5,
            align_center_cols={1, 2})
    r.p("Lá kim tối hơn (V thấp hơn), tán kém đặc và mật độ cạnh thấp hơn (kết cấu mịn, đều) so với lá rộng; đây "
        "là các khác biệt mà bộ đặc trưng màu và kết cấu khai thác.")
    r.figure(FIG / "15_genus_feature_boxplots.png", "Phân bố bốn thuộc tính theo chi: hộp = khoảng tứ phân vị, "
             "vạch giữa = trung vị", 16)


def sec_info_value(r: Report, fa: dict, num: str):
    """Trình bày giá trị thông tin của từng khối và toàn bộ vector."""
    r.h(2, f"{num}. Đánh giá định lượng giá trị thông tin của các đặc trưng")
    n_all = fa.get("n_labeled_all")
    genera = fa["genera"]
    r.p("Giá trị thông tin của một đặc trưng là mức độ nó giúp phân biệt các cây khác loại trong khi vẫn giữ các "
        "cây cùng loại ở gần nhau. Quy trình thực nghiệm như sau.")
    r.bullets([
        ("Tập dữ liệu đánh giá: ", f"{fa['n_labeled']} ảnh thuộc {len(genera)} chi có từ "
                                   f"{fa.get('min_genus_images', 9)} ảnh trở lên ("
                                   + ", ".join(f"{g} {c}" for g, c in genera.items()) + ")"
                                   + (f", lấy từ {n_all} ảnh có nhãn chi; các chi ít ảnh hơn bị bỏ vì không đủ mẫu để "
                                      "ước lượng phương sai trong chi." if n_all else ".")),
        ("Chuẩn hoá: ", "mỗi khối dùng đúng độ đo của bộ chứa nó; với độ đo L2, các chiều được chuẩn hoá z-score theo "
                        f"trung bình và độ lệch chuẩn tính trên chính {fa['n_labeled']} ảnh này."),
        ("Tỉ số Fisher: ", f"[{REF['fisher']}] trung bình theo từng chiều (đã chuẩn hoá z-score) của tỉ số phương sai "
                           "giữa các chi / phương sai trong cùng chi. Càng lớn, chiều đó càng tách các chi."),
        ("Tỉ số tách: ", "khoảng cách trung bình giữa hai ảnh khác chi chia cho khoảng cách trung bình giữa hai ảnh "
                         "cùng chi. Lớn hơn 1 nghĩa là đặc trưng đặt ảnh cùng chi gần nhau hơn."),
        ("Độ chính xác 1-NN: ", f"[{REF['knn']}] đánh giá kiểu bỏ-một (leave-one-out): lần lượt lấy mỗi ảnh làm truy "
                                "vấn, tìm ảnh gần nhất trong các ảnh còn lại và tính tỉ lệ ảnh mà ảnh gần nhất có cùng "
                                "chi."),
        ("Mức ngẫu nhiên: ", f"độ chính xác 1-NN khi nhãn bị xáo trộn ngẫu nhiên, lấy trung bình qua "
                             f"{fa.get('chance_permutations', 200)} lần hoán vị nhãn: {_f(fa['nn1_chance'], 3)}. Giá trị "
                             "này xấp xỉ tổng bình phương tỉ lệ ảnh của từng chi (Σ p², p là tỉ lệ ảnh của một chi)"
                             + (f" ({_f(fa['nn1_chance_formula'], 3)})" if fa.get("nn1_chance_formula") else "")
                             + ", tức xác suất hai ảnh chọn ngẫu nhiên cùng chi."),
    ] + ([("1-NN khác tác giả: ", "như 1-NN nhưng không cho phép ảnh gần nhất là ảnh của cùng tác giả. Bộ dữ liệu có "
                                  "nhiều loạt ảnh cùng tác giả, cùng nơi chụp (mục 2.6), nên chỉ số này phản ánh đúng "
                                  "hơn khả năng nhận ra cây cùng chi nhưng là cây khác.")]
         if "nn1_acc_xauthor" in fa["sets"][next(iter(fa["sets"]))] else []))
    xa = "nn1_acc_xauthor" in fa["sets"][next(iter(fa["sets"]))]
    rows = []
    for b in sorted(fa["blocks"], key=lambda x: -x["nn1_acc"]):
        rows.append([SET_VI[b["set"]], f"{b['block']} ({BLOCK_VI.get(b['block'], '')})", str(b["dim"]),
                     METRIC_VI.get(b["metric"], b["metric"]), _f(b["fisher"]), _f(b["sep_ratio"]), _f(b["nn1_acc"])]
                    + ([_f(b["nn1_acc_xauthor"])] if xa else []))
    r.table(["Bộ", "Khối", "Chiều", "Độ đo", "Fisher", "Tỉ số tách", "1-NN"] + (["1-NN khác TG"] if xa else []), rows,
            widths=[2.3, 4.4, 1.3, 1.8, 1.5, 1.6, 1.4] + ([1.7] if xa else []),
            caption="Giá trị thông tin của từng khối đặc trưng (xếp theo độ chính xác 1-NN)", size=9,
            align_center_cols=set(range(2, 8)))
    sets = fa["sets"]
    r.table(["Bộ đặc trưng", "Chiều", "Fisher", "Tỉ số tách", "1-NN"] + (["1-NN khác TG"] if xa else []),
            [[SET_VI[s], str(v["dim"]), _f(v["fisher"]), _f(v["sep_ratio"]), _f(v["nn1_acc"])]
             + ([_f(v["nn1_acc_xauthor"])] if xa else []) for s, v in sets.items()],
            widths=[4.0, 1.8, 2.2, 2.2, 2.2] + ([2.6] if xa else []), caption="Giá trị thông tin của cả bộ đặc trưng",
            size=9.5, align_center_cols=set(range(1, 6)))
    blocks = sorted(fa["blocks"], key=lambda x: -x["nn1_acc"])
    best_fisher = max(fa["blocks"], key=lambda x: x["fisher"])
    weak = [b for b in fa["blocks"] if b["sep_ratio"] < 1.03]
    r.p("Nhận xét:", bold=True)
    r.bullets([
        f"Mọi bộ đặc trưng đều có tỉ số tách > 1 và 1-NN cao hơn mức ngẫu nhiên ({_f(fa['nn1_chance'], 3)}), tức "
        f"đều mang thông tin về loài cây. Khối có 1-NN cao nhất là {blocks[0]['block']} "
        f"({SET_VI[blocks[0]['set']].lower()}, {_f(blocks[0]['nn1_acc'])}), gấp "
        f"{_f(blocks[0]['nn1_acc'] / max(fa['nn1_chance'], 1e-9), 1)} lần ngẫu nhiên.",
        f"Khối có tỉ số Fisher lớn nhất là {best_fisher['block']} ({_f(best_fisher['fisher'])}): ít chiều nhưng mỗi "
        f"chiều tách chi tốt, nên là đặc trưng “tìm sự khác biệt” rất hiệu quả trên mỗi chiều lưu trữ.",
        "Sau khi tách nền, các khối màu chỉ mô tả chính cây; khối hsv_grid (màu theo vị trí trên tán) mang nhiều "
        "thông tin hơn hsv_fg vì phân biệt được cả cách bố trí màu (thân lộ, ngọn sáng) chứ không chỉ tổng màu.",
        "Các khối hình dạng có 1-NN thấp hơn khi dùng riêng vì cùng một chi có nhiều dáng (tuổi cây, cắt tỉa, gió) "
        "và hình bao chỉ là hình chiếu 2D. Chúng không dùng màu nên bổ sung thông tin khác với bộ màu, dù vẫn chịu "
        "ảnh hưởng gián tiếp của mùa và ánh sáng qua mặt nạ (cây trụi lá có tán thưa, solidity thấp; ảnh ngược sáng "
        "khó tách nền), nên được giữ trong tổ hợp có trọng số."
        + (f" Các khối có tỉ số tách gần 1 ({', '.join(b['block'] for b in weak)}) mang ít thông tin về chi và "
           f"chủ yếu mô tả bố cục, hình bóng tổng thể của ảnh." if weak else ""),
    ] + ([_xauthor_note(fa)] if "nn1_acc_xauthor" in fa["sets"][next(iter(fa["sets"]))] else []))


def _xauthor_note(fa: dict) -> str:
    sets = fa["sets"]
    best = max(sets, key=lambda s: sets[s]["nn1_acc_xauthor"])
    blocks = sorted(fa["blocks"], key=lambda b: b["nn1_acc"] - b["nn1_acc_xauthor"])
    small, big = blocks[:3], blocks[-2:][::-1]
    fmt = lambda bs: ", ".join(f"{b['block']} ({_f(b['nn1_acc'])} → {_f(b['nn1_acc_xauthor'])})" for b in bs)  # noqa: E731
    return (f"Khi loại ảnh cùng tác giả, độ chính xác 1-NN của mọi bộ đều giảm, tức một phần kết quả 1-NN đến từ việc "
            f"tìm lại ảnh trong cùng loạt chụp. Giảm mạnh nhất là {fmt(big)}; giảm ít nhất là {fmt(small)}. Dù vậy "
            f"mọi bộ vẫn trên mức ngẫu nhiên ({_f(fa['nn1_chance'])}); bộ cao nhất là {SET_VI[best].lower()} "
            f"({_f(sets[best]['nn1_acc_xauthor'])}).")


def sec_example(r: Report, fa: dict, num: str):
    """Minh họa bằng hai ảnh A, B cùng chi và một ảnh C khác chi, kèm giá trị đặc trưng và khoảng cách."""
    ex = fa["example"]
    g = ex["genera"]
    r.h(2, f"{num}. Ví dụ minh hoạ: đặc trưng tìm sự tương đồng và sự khác biệt")
    r.p(f"Chọn ba ảnh trong các ảnh tách nền sạch dùng để minh hoạ (mục 2.2): A và B cùng chi {g[0]} (hai cây khác "
        f"nhau, khác tác giả; B là ảnh cùng chi có hình dạng gần A nhất), C thuộc chi {g[2]} (ảnh gần nhất với toàn "
        f"chi theo hình dạng). Bảng {r.tab_no + 1} liệt kê giá trị một số đặc trưng và khoảng cách giữa từng cặp theo mỗi bộ "
        "đặc trưng.")
    r.figure(FIG / "16_similarity_triplet.png", f"Ba ảnh minh hoạ: A, B ({g[0]}) và C ({g[2]})", 15)
    rows = [[k] + [_f(v, 1 if k.startswith("Sắc độ H") else 3) for v in vals] for k, vals in ex["values"].items()]
    r.table(["Đặc trưng", "Ảnh A", "Ảnh B", "Ảnh C"], rows, widths=[7, 3, 3, 3],
            caption="Giá trị đặc trưng của ba ảnh minh hoạ", size=9.5, align_center_cols={1, 2, 3})
    d = ex["distances"]
    yes = lambda c: "có" if c else "không"  # noqa: E731
    rows = [[SET_VI[s], METRIC_VI.get(v["metric"], v["metric"]), _f(v["AB"]), _f(v["AC"]), _f(v["BC"]), yes(v["AB"] < v["AC"]),
             yes(v["AB"] < min(v["AC"], v["BC"]))] for s, v in d.items()]
    r.p("Bảng khoảng cách dùng hai tiêu chí, ghi rõ để tránh nhầm lẫn: (1) truy vấn bằng ảnh A thì B có xếp trước C "
        "không, tức d(A,B) < d(A,C); (2) cặp cùng chi A–B có phải cặp gần nhau nhất trong ba cặp không, tức "
        "d(A,B) < min(d(A,C), d(B,C)). Tiêu chí (2) chặt hơn tiêu chí (1).")
    r.table(["Bộ đặc trưng", "Độ đo", "d(A,B)", "d(A,C)", "d(B,C)", "(1) B gần A hơn C?", "(2) A–B gần nhất?"],
            rows, widths=[2.9, 1.8, 1.7, 1.7, 1.7, 3.0, 3.0],
            caption="Khoảng cách giữa các cặp ảnh theo từng bộ đặc trưng", size=9.5,
            align_center_cols={1, 2, 3, 4, 5, 6})
    c1 = [SET_VI[s].lower() for s, v in d.items() if v["AB"] < v["AC"]]
    c2 = [SET_VI[s].lower() for s, v in d.items() if v["AB"] < min(v["AC"], v["BC"])]
    bad = [SET_VI[s].lower() for s, v in d.items() if not v["AB"] < v["AC"]]
    r.p(f"Khi truy vấn bằng ảnh A, {len(c1)}/{len(d)} bộ đặc trưng ({', '.join(c1)}) xếp B (cùng chi) gần A hơn C "
        f"(khác chi); theo tiêu chí chặt hơn, {len(c2)}/{len(d)} bộ ({', '.join(c2) or 'không bộ nào'}) có A–B là cặp "
        "gần nhau nhất. Các bộ này vừa giúp tìm sự tương đồng (A–B nhỏ) vừa tìm sự khác biệt (A–C lớn)."
        + (f" Bộ {', '.join(bad)} cho kết quả ngược lại ở ví dụ này, minh hoạ rằng không bộ đặc trưng nào đúng "
           "trong mọi trường hợp và vì sao hệ thống kết hợp nhiều bộ theo trọng số." if bad else "")
        + _hue_note(ex, d))


def _hue_note(ex: dict, d: dict) -> str:
    """Giải thích trường hợp bộ màu xếp hai ảnh cùng chi xa nhau do sắc độ tán khác rõ."""
    hue = next((v for k, v in ex["values"].items() if k.startswith("Sắc độ H")), None)
    if not hue or "color" not in d or d["color"]["AB"] < d["color"]["AC"] or abs(hue[0] - hue[1]) < 30:
        return ""
    return (f" Bộ màu tách A và B vì sắc độ trung bình vùng cây của hai ảnh chênh nhau {abs(hue[0] - hue[1]):.0f}° "
            f"(A: {hue[0]:.0f}°, B: {hue[1]:.0f}°): tán lá ở hai trạng thái màu khác nhau, như xanh mùa hè và vàng nâu "
            "mùa thu. Đây đúng là trường hợp cần đặc trưng hình dạng và kết cấu, vốn không phụ thuộc trực tiếp vào màu, "
            "để nhận ra hai cây cùng chi.")
