"""Sinh bao cao docx + pdf tu ma nguon, CSDL va ket qua danh gia.   python scripts/build_docs.py

Moi so lieu trong bao cao duoc doc tu: data/manifest.csv, data/queries.csv, data/manual_exclude.csv,
results/excluded_images.csv, results/evaluation.json, results/index_meta.json, results/query_examples/*.json,
db/tree_features.sqlite va cac hinh trong docs/figures/.
"""
from __future__ import annotations

import csv
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from docx.shared import Cm, Pt  # noqa: E402
from docx_helpers import Report  # noqa: E402
from report_refs import REF, REFERENCES  # noqa: E402
from report_analysis_sections import sec_example, sec_info_value, sec_quant_dataset  # noqa: E402
from treedb import config, db  # noqa: E402

FIG = config.FIG_DIR
ASSETS = config.ROOT / "docs" / "assets"  # logo PTIT + khung bia
OUT_DOCX = config.ROOT / "docs" / "BaoCao_HeCSDL_AnhCay.docx"
SOFFICE = Path(r"C:\Program Files\LibreOffice\program\soffice.exe")
GROUP = {"name": "Nhóm 27", "class": "D23 – Lớp 2", "class_no": "02", "no": "27",
         "members": [("Nguyễn Văn Đăng", "B23DCCN119"), ("Trịnh Anh Tú", "B23DCCN876"), ("Trần Việt Anh", "B23DCCN050")]}
SEG_CUTOUT_TEXT = (
    "Từ mặt nạ, ảnh tách nền được tạo như sau: lấy bản đồ lớp “tree” của SegFormer ở độ phân giải đầy đủ (nội suy "
    "song tuyến hiệu số logit “tree” – logit lớn nhất của lớp khác lên 512×512 rồi lấy ngưỡng 0) để viền tán lá "
    "mịn; chỉ giữ các điểm ảnh nằm trong lân cận 9 px của mặt nạ hình bao (bỏ cây hậu cảnh) và không có màu bầu "
    "trời (bỏ khe trời giữa các cành của cây trụi lá); làm mềm viền bằng lọc Gauss σ = 1 px rồi ghép cây lên nền "
    "trắng. Ảnh kết quả được lưu vào CSDL; ảnh truy vấn đi qua đúng các bước này. Hạn chế: mô hình xếp hàng rào cây "
    "bụi hoặc hàng cây ở đường chân trời dính liền gốc cây vào lớp “tree” nên đôi khi còn sót một dải cây thấp ở "
    "chân ảnh; với cây ngược sáng lúc hoàng hôn, khe trời màu cam giữa các cành có thể chưa bị loại hết.")
SEG_FIG_CAPTION = ("Tách nền: ảnh chuẩn hoá (trên), mặt nạ hình bao của cây (giữa) và ảnh đã tách nền lưu trong "
                   "CSDL (dưới)")
GROUP_VI = {"broadleaf": "lá rộng", "conifer": "lá kim", "unknown": "chưa rõ"}
REJECT_VI = {"aspect": "tỉ lệ khung hình", "badcat": "category không phù hợp", "small": "ảnh quá nhỏ",
             "badword": "tiêu đề có từ khoá loại trừ", "mime": "định dạng file", "palm": "cây cọ"}


def sec_references(r: Report, title: str = "Tài liệu tham khảo"):
    r.h(1, title)
    for i, (_, text) in enumerate(REFERENCES, 1):
        para = r.doc.add_paragraph()
        para.paragraph_format.left_indent = Cm(1.0)
        para.paragraph_format.first_line_indent = Cm(-1.0)
        para.paragraph_format.space_after = Pt(4)
        para.add_run(f"[{i}]\t{text}")


def _color_distance(r: Report, fa: dict | None):
    """Cong thuc khoang cach mau: cong L1 cua cac khoi (khong chuan hoa rieng) + ti le dong gop do duoc."""
    r.pm("Khoảng cách màu giữa hai ảnh $X$, $Y$ là khoảng cách L1 trên toàn bộ vector. Vì các khối được nối liền rồi "
         "cộng thẳng, không chuẩn hoá riêng từng khối, khoảng cách này bằng tổng khoảng cách L1 của từng khối $b$; với một "
        f"biểu đồ đã chuẩn hoá L1, khoảng cách L1 liên hệ với độ giao của hai biểu đồ [{REF['swain']}]:")
    r.eq(r"d_{\mathrm{mau}}(X,Y)=\sum_{j}{\left|x_j-y_j\right|}=\sum_{b}{\sum_{j\in b}{\left|x_j-y_j\right|}},\qquad "
         r"\sum_{j}{\left|h_j-h'_j\right|}=2\left(1-\sum_{j}{\min\left(h_j,h'_j\right)}\right)",
         "d(màu) = Σ_j |x_j − y_j| = Σ_khối Σ_{j∈khối} |x_j − y_j|;   Σ|h_j − h'_j| = 2(1 − Σ min(h_j, h'_j))")
    r.p("Khoảng cách của một biểu đồ nhận giá trị 0 khi hai phân bố màu trùng nhau và tối đa 2 khi không có màu chung. "
        "Vì vậy "
        "mỗi khối có trọng số ngầm khác nhau: hsv_grid gồm 9 biểu đồ (tối đa 18), hsv_fg và pwh mỗi khối tối đa 2, "
        "hsv_cum có mọi phần tử không quá 1/72 (tối đa 1), còn moment màu gồm 9 giá trị nằm trong [0, 1] hoặc (−1, 1).")
    if fa and fa.get("color_block_share"):
        cb = fa["color_block_share"]
        rows = [[b, str(v["dim"]), f"{v['mean']:.3f}".replace(".", ","), pct(v["share"])]
                for b, v in sorted(cb["blocks"].items(), key=lambda kv: -kv[1]["share"])]
        rows.append(["Cả bộ màu", str(sum(v["dim"] for v in cb["blocks"].values())),
                     f"{cb['mean_total']:.3f}".replace(".", ","), "100%"])
        r.table(["Khối", "Chiều", "L1 trung bình giữa 2 ảnh", "Tỉ lệ đóng góp"], rows, widths=[4, 2.2, 5, 4],
                caption="Đóng góp của từng khối vào khoảng cách màu (đo trên 4 000 cặp ảnh ngẫu nhiên trong CSDL)",
                size=10, align_center_cols={1, 2, 3})
        top = max(cb["blocks"].items(), key=lambda kv: kv[1]["share"])
        low = min(cb["blocks"].items(), key=lambda kv: kv[1]["share"])
        r.p(f"Như vậy khoảng cách màu chủ yếu do khối {top[0]} quyết định (khoảng {pct(top[1]['share'])}), còn khối "
            f"{low[0]} gần như không ảnh hưởng (khoảng {pct(low[1]['share'])}). Khi kết hợp với các bộ khác, d(màu) "
            "được chia cho thang đo của bộ màu (khoảng cách màu trung bình giữa hai ảnh ngẫu nhiên) nên mức chênh lệch này chỉ "
            "nằm bên trong bộ màu. Hướng cải tiến là chuẩn hoá từng khối theo thang đo riêng rồi gán trọng số cho từng "
            "khối.")


def _color_formulas(r: Report):
    """Cong thuc cua cac khoi mau (khop voi src/treedb/features/color.py)."""
    r.pm("Với $R$ là tập điểm ảnh cây (hoặc điểm ảnh cây trong một ô của lưới 3×3 với hsv_grid) và $q(p)$ là chỉ số "
         "ô màu HSV chứa điểm ảnh $p$, biểu đồ màu được chuẩn hoá để tổng bằng 1; biểu đồ luỹ tích cộng dồn các ô màu theo thứ "
        "tự lượng tử hoá và chia cho 72:")
    r.eq(r"h_j=\frac{1}{|R|}\sum_{p\in R}{\left[q(p)=j\right]},\qquad ch_i=\frac{1}{72}\sum_{j=1}^{i}{h_j}",
         "h(j) = (số điểm ảnh của R thuộc ô màu j) / |R|;   ch(i) = [h(1) + … + h(i)] / 72")
    r.pm("Biểu đồ theo trọng số (PWH): mỗi điểm ảnh cây $p$ chia một đơn vị trọng số cho 4 màu đại diện gần nhất "
         "$N_4(p)$ theo khoảng cách CIE Lab $d_k(p)$ tới màu đại diện $c_k$, rồi cộng trên toàn vùng cây ($N$ điểm ảnh):")
    r.eq(r"w_k(p)=\frac{1/\left(1+d_k(p)\right)}{\sum_{k'\in N_4(p)}{1/\left(1+d_{k'}(p)\right)}},\qquad "
         r"\mathrm{pwh}_k=\frac{1}{N}\sum_{p}{w_k(p)}",
         "w_k(p) = [1/(1 + d_k(p))] / Σ_{k' ∈ N4(p)} 1/(1 + d_k'(p));   pwh_k = (1/N) Σ_p w_k(p)")
    r.pm(r"Moment màu trên kênh $c\in\{H,S,V\}$ ($P_{c,i}$ là giá trị của điểm ảnh thứ $i$, đã đưa về $[0,1]$); độ "
         r"lệch được nén về $(-1,1)$ bằng hàm tanh:")
    r.eq(r"\mu_c=\frac{1}{N}\sum_{i=1}^{N}{P_{c,i}},\qquad \sigma_c=\sqrt{\frac{1}{N}\sum_{i=1}^{N}{\left(P_{c,i}-"
         r"\mu_c\right)^2}},\qquad s_c=\tanh\left(\frac{1}{N\sigma_c^3}\sum_{i=1}^{N}{\left(P_{c,i}-\mu_c\right)^3}\right)",
         "μ_c = (1/N) Σ P_c,i;   σ_c = sqrt((1/N) Σ (P_c,i − μ_c)²);   s_c = tanh((1/(N σ_c³)) Σ (P_c,i − μ_c)³)")


def _shape_formulas(r: Report):
    """Cong thuc cua cac khoi hinh dang (khop voi src/treedb/features/shape.py)."""
    r.pm(r"Gọi $M$ là mặt nạ cây, $|M|$ là số điểm ảnh của cây, $W\times H$ là kích thước ảnh, $w_b\times h_b$ là kích "
         r"thước hình chữ nhật cơ bản (khung bao) và $\mathrm{conv}(M)$ là bao lồi. Một số thước đo vùng (khối region), "
         r"với $a$, $b$ là bán trục lớn và nhỏ của elip có cùng moment bậc hai với vùng cây:")
    r.eq(r"A=\frac{|M|}{WH},\quad r=\frac{h_b}{w_b},\quad E=\frac{|M|}{w_bh_b},\quad S=\frac{|M|}"
         r"{\left|\mathrm{conv}(M)\right|},\quad e=\sqrt{1-\frac{b^2}{a^2}}",
         "A = |M|/(W·H);  r = h_b/w_b;  E = |M|/(w_b·h_b);  S = |M|/|conv(M)|;  e = sqrt(1 − b²/a²)")
    r.pm(f"Moment Hu [{REF['hu']}] được xây dựng từ moment trung tâm " + r"$\mu_{pq}$ và moment chuẩn hoá $\eta_{pq}$; "
         r"7 bất biến $\phi_1,\dots,\phi_7$ (công thức của $\phi_1$, $\phi_2$ ở dưới, các bất biến còn lại là tổ hợp bậc "
         r"ba của $\eta_{pq}$) được lấy logarit vì chênh nhau nhiều bậc:")
    r.eq(r"\mu_{pq}=\sum_{x}{\sum_{y}{(x-\bar{x})^p(y-\bar{y})^qM(x,y)}},\qquad \eta_{pq}=\frac{\mu_{pq}}"
         r"{\mu_{00}^{1+(p+q)/2}}",
         "μ_pq = Σ_x Σ_y (x − x̄)^p (y − ȳ)^q M(x,y);   η_pq = μ_pq / μ_00^(1+(p+q)/2)")
    r.eq(r"\phi_1=\eta_{20}+\eta_{02},\qquad \phi_2=\left(\eta_{20}-\eta_{02}\right)^2+4\eta_{11}^2,\qquad "
         r"H_i=-\mathrm{sign}(\phi_i)\log_{10}\left|\phi_i\right|",
         "φ1 = η20 + η02;  φ2 = (η20 − η02)² + 4η11²;  H_i = −sign(φ_i)·log10|φ_i|")
    r.pm(r"Lưới 8×8 chia khung bao thành 64 ô $C_{uv}$; hệ số Fourier [" + REF["fourier"] + r"] tính trên đường bao "
         r"ngoài lấy mẫu $K=128$ điểm $z_k=x_k+i\,y_k$ (bỏ $F_0$ để bất biến tịnh tiến, chia $|F_1|$ để bất biến tỉ lệ, "
         r"lấy biên độ để bất biến xoay và điểm bắt đầu); profile chia khung bao thành 16 dải ngang $B_t$:")
    r.eq(r"g_{uv}=\begin{cases}1, & |M\cap C_{uv}|>0{,}15\,|C_{uv}|\\ 0, & \text{ngược lại}\end{cases},\qquad "
         r"f_m=\frac{\left|F_{m+1}\right|}{\left|F_1\right|},\quad F_m=\sum_{k=0}^{K-1}{z_ke^{-2\pi imk/K}}",
         "g_uv = 1 nếu |M ∩ C_uv| > 0,15·|C_uv|, ngược lại 0;   f_m = |F_(m+1)|/|F_1|, F_m = Σ_k z_k·e^(−2πimk/K)")
    r.eq(r"w_t=\frac{1}{w_b}\left|\left\{x:\exists y\in B_t,\ M(x,y)=1\right\}\right|,\quad t=1,\dots,16",
         "w_t = (số cột của dải B_t có điểm ảnh cây) / w_b,  t = 1…16")


def _texture_formulas(r: Report):
    """Cong thuc cua cac khoi ket cau (khop voi src/treedb/features/texture.py)."""
    r.pm(r"GLCM [" + REF["glcm"] + r"]: ảnh xám trong khung bao được lượng tử hoá $L=32$ mức; $P(i,j)$ là xác suất hai "
         r"điểm ảnh cách nhau $d$ ($d=1,3$) theo hướng $\theta$ (0°, 45°, 90°, 135°) có mức xám $i$ và $j$; mỗi thuộc "
         r"tính lấy trung bình theo 4 hướng, contrast được chia cho $(L-1)^2$ và dissimilarity chia cho $L-1$ để về $[0,1]$:")
    r.eq(r"\mathrm{Con}=\sum_{i,j}{(i-j)^2P(i,j)},\quad \mathrm{Dis}=\sum_{i,j}{|i-j|P(i,j)},\quad "
         r"\mathrm{Hom}=\sum_{i,j}{\frac{P(i,j)}{1+(i-j)^2}}",
         "Con = Σ (i−j)² P(i,j);  Dis = Σ |i−j| P(i,j);  Hom = Σ P(i,j)/(1+(i−j)²)")
    r.eq(r"\mathrm{Ene}=\sqrt{\sum_{i,j}{P(i,j)^2}},\qquad \mathrm{Cor}=\sum_{i,j}{\frac{(i-\mu_i)(j-\mu_j)P(i,j)}"
         r"{\sigma_i\sigma_j}}",
         "Ene = sqrt(Σ P(i,j)²);  Cor = Σ (i−μ_i)(j−μ_j) P(i,j) / (σ_i σ_j)")
    r.pm(r"LBP [" + REF["lbp"] + r"]: mức xám $g_c$ của điểm trung tâm được so sánh với $P$ điểm lân cận $g_p$ trên "
         r"đường tròn bán kính $R$; chỉ giữ các mẫu đồng nhất (tối đa hai lần chuyển 0↔1) nên biểu đồ có $P+2$ ô:")
    r.eq(r"\mathrm{LBP}_{P,R}=\sum_{p=0}^{P-1}{s\left(g_p-g_c\right)2^p},\qquad s(u)=\begin{cases}1, & u\geq 0\\ "
         r"0, & u<0\end{cases}",
         "LBP(P,R) = Σ_{p=0}^{P−1} s(g_p − g_c)·2^p,  s(u) = 1 nếu u ≥ 0, ngược lại 0")
    r.pm(r"Hướng cạnh: gradient Sobel $G_x$, $G_y$ cho độ lớn $G$ và hướng $\theta$; biểu đồ 8 hướng $e_k$ được tích luỹ "
         r"theo độ lớn, mật độ cạnh $\rho$ là tỉ lệ điểm ảnh cây có $G>60$:")
    r.eq(r"G=\sqrt{G_x^2+G_y^2},\quad \theta=\arctan\frac{G_y}{G_x}\ (\mathrm{mod}\ \pi),\quad "
         r"e_k=\frac{\sum_{\theta_p\in k}{G_p}}{\sum_{p}{G_p}},\quad \rho=\frac{\left|\left\{p\in M:G_p>60\right\}"
         r"\right|}{|M|}",
         "G = sqrt(Gx² + Gy²);  θ = arctan(Gy/Gx) mod π;  e_k = Σ_{θ_p∈k} G_p / Σ G_p;  ρ = |{p ∈ M: G_p > 60}|/|M|")
    r.pm(r"Tamura [" + REF["tamura"] + r"]: độ thô $F_{crs}$ là trung bình $\log_2$ của kích thước cửa sổ "
         r"$S_{best}(p)\in\{2^1,\dots,2^5\}$ cho chênh lệch trung bình lớn nhất tại mỗi điểm ảnh cây, chia cho 5; độ "
         r"tương phản dùng độ lệch chuẩn $\sigma$ và độ nhọn $\alpha_4=\mu_4/\sigma^4$ của mức xám (chia 128 để về khoảng "
         r"$[0,1]$); tính định hướng dùng tỉ lệ $p_k$ của cạnh mạnh ($G>30$) trong 16 hướng:")
    r.eq(r"F_{crs}=\frac{1}{5|M|}\sum_{p\in M}{\log_2S_{best}(p)},\quad F_{con}=\frac{\sigma}{128\,\alpha_4^{1/4}},"
         r"\quad F_{dir}=1+\frac{\sum_{k=1}^{16}{p_k\ln p_k}}{\ln 16}",
         "F_crs = (1/(5|M|)) Σ log2 S_best(p);  F_con = σ/(128·α4^(1/4));  F_dir = 1 + Σ p_k ln p_k / ln 16")
    r.pm(r"DCT [" + REF["dct"] + r"]: ảnh xám $f$ thu về $N=64$, giữ 6×6 hệ số tần số thấp nhất ($0\leq u,v<6$) trừ "
         r"hệ số DC $C(0,0)$, chia cho $255N/4$ để về cùng thang:")
    r.eq(r"C(u,v)=\alpha(u)\alpha(v)\sum_{x=0}^{N-1}{\sum_{y=0}^{N-1}{f(x,y)\cos\frac{(2x+1)u\pi}{2N}\cos\frac{(2y+1)"
         r"v\pi}{2N}}}",
         "C(u,v) = α(u)α(v) Σ_x Σ_y f(x,y)·cos((2x+1)uπ/2N)·cos((2y+1)vπ/2N)")


def _texture_background_note(r: Report, fa: dict | None):
    """Muc 5: GLCM va DCT chua nen trang - neu ro va dinh luong."""
    tb = (fa or {}).get("texture_background")
    if not tb:
        return
    r.p(f"Lưu ý về nền trắng trong bộ kết cấu: vì GLCM tính trên cả khung bao của cây và DCT tính trên toàn ảnh, hai "
        f"khối này có chứa nền trắng. Đo trên {tb['n']} ảnh của CSDL, nền trắng chiếm trung vị {pct(tb['bbox']['50'])} "
        f"khung bao (50% số ảnh trong khoảng {pct(tb['bbox']['25'])}–{pct(tb['bbox']['75'])}) và "
        f"{pct(tb['image']['50'])} toàn ảnh. Do đó GLCM phản ánh cả độ thưa của tán (nhiều khe nền trắng thì độ tương "
        "phản cao), còn DCT chủ yếu mô tả hình bóng của cây trên nền trắng. LBP, hướng cạnh và Tamura chỉ lấy thống "
        "kê tại các điểm ảnh cây, nhưng ở viền tán các điểm lân cận và cạnh vẫn chạm nền trắng. Hướng cải tiến là "
        "chỉ đếm các cặp điểm ảnh cùng thuộc cây khi lập GLCM và tính DCT trên mặt nạ.")


def _l2_block_note(r: Report, fa: dict | None):
    """Muc 4: cach chuan hoa va ket hop cac khoi trong bo hinh dang / ket cau (L2 tren z-score)."""
    r.pm(r"Cách chuẩn hoá và kết hợp các khối trong bộ hình dạng và bộ kết cấu: mọi chiều $j$ của bộ được chuẩn hoá "
         r"z-score theo trung bình $\mu_j$ và độ lệch chuẩn $\sigma_j$ của chiều đó trên toàn CSDL (lưu trong bảng "
         r"feature_stats), rồi khoảng cách giữa hai ảnh là khoảng cách Euclid trên toàn bộ vector:")
    r.eq(r"z_j=\frac{x_j-\mu_j}{\sigma_j},\qquad d(X,Y)=\sqrt{\sum_{j}{\left(z_j(X)-z_j(Y)\right)^2}}",
         "z_j = (x_j − μ_j)/σ_j;   d(X,Y) = sqrt(Σ_j (z_j(X) − z_j(Y))²)")
    lb = (fa or {}).get("l2_block_share")
    if not lb:
        return
    r.p("Các khối không có trọng số riêng: sau chuẩn hoá, mỗi chiều có phương sai 1 nên đóng góp kỳ vọng của một khối "
        "vào bình phương khoảng cách tỉ lệ với số chiều của khối. Tỉ lệ đóng góp đo trên 4 000 cặp ảnh "
        f"ngẫu nhiên (Bảng {r.tab_no + 1}).")
    rows = []
    for s, title in (("shape", "Hình dạng"), ("texture", "Kết cấu / bố cục")):
        if s not in lb:
            continue
        tot = sum(v["dim"] for v in lb[s]["blocks"].values())
        for b, v in lb[s]["blocks"].items():
            rows.append([title, b, str(v["dim"]), pct(v["dim"] / tot), pct(v["share"])])
    r.table(["Bộ", "Khối", "Chiều", "Tỉ lệ số chiều", "Đóng góp đo được"], rows, widths=[3.6, 2.6, 1.8, 3.6, 3.6],
            caption="Đóng góp của từng khối vào bình phương khoảng cách L2 (bộ hình dạng và bộ kết cấu)", size=10,
            align_center_cols={2, 3, 4})
    big = {s: max(lb[s]["blocks"].items(), key=lambda kv: kv[1]["share"]) for s in lb}
    r.p("Như vậy khối nhiều chiều chi phối khoảng cách: "
        + "; ".join(f"{b} chiếm khoảng {pct(v['share'])} ở bộ {'hình dạng' if s == 'shape' else 'kết cấu'}"
                    for s, (b, v) in big.items())
        + ". Hướng cải tiến là chia khoảng cách của từng khối cho căn bậc hai số chiều của khối, hoặc gán trọng số "
          "cho từng khối theo giá trị thông tin đo được ở mục đánh giá giá trị thông tin.")


def _avg_kb(folder: Path) -> float:
    sizes = [p.stat().st_size for p in Path(folder).glob("*.jpg")]
    return sum(sizes) / max(len(sizes), 1) / 1024


# ---------------------------------------------------------------------------------------
# Nap so lieu
# ---------------------------------------------------------------------------------------
def load_context() -> dict:
    ctx: dict = {}
    rows = list(csv.DictReader(open(config.MANIFEST, encoding="utf-8")))
    ctx["manifest"] = rows
    ctx["queries"] = list(csv.DictReader(open(config.QUERY_MANIFEST, encoding="utf-8")))
    ctx["manual_excluded"] = list(csv.DictReader(open(config.MANUAL_EXCLUDE, encoding="utf-8"))) \
        if config.MANUAL_EXCLUDE.exists() else []
    gate = config.RESULTS_DIR / "excluded_images.csv"
    ctx["gate_excluded"] = list(csv.DictReader(open(gate, encoding="utf-8"))) if gate.exists() else []
    raw = config.RAW_MANIFEST
    # dem ban ghi CSV (khong dem dong: cot category cua vai ban ghi co ky tu xuong dong)
    raw_rows = list(csv.DictReader(open(raw, encoding="utf-8"))) if raw.exists() else []
    ctx["n_raw"] = len(raw_rows) or None
    raw_titles = {r_["commons_title"] for r_ in raw_rows}
    ctx["n_manual_matched"] = sum(1 for e in ctx["manual_excluded"] if e["source_title"] in raw_titles)
    if ctx["n_raw"]:   # so anh bi loai o buoc chuan hoa + khu trung lap (anh trung lap hoac loi doc)
        ctx["n_dedup_removed"] = ctx["n_raw"] - ctx["n_manual_matched"] - len(rows) - len(ctx["queries"])
    cache = config.CACHE_DIR / "commons_info.json"
    ctx["n_candidates"] = len(json.loads(cache.read_text(encoding="utf-8"))) if cache.exists() else None
    log = config.RESULTS_DIR / "build_dataset.log"
    ctx["filter_line"] = ""
    if log.exists():
        m = re.search(r"\[filter\] chap nhan (\d+) / (\d+); loai: (\{.*\})", log.read_text(encoding="utf-8"))
        if m:
            ctx["filter_line"] = m.group(0)
            ctx["n_accept"], ctx["n_total"], ctx["rejects"] = int(m.group(1)), int(m.group(2)), eval(m.group(3))
    # cache va log khong dua len kho ma -> dung so lieu da luu trong results/collect_stats.json. So lieu nay la cua
    # lan chay da tao ra bo du lieu, nen duoc uu tien hon cache (cache co the da duoc cap nhat sau, vd. 3540 file)
    collect = config.RESULTS_DIR / "collect_stats.json"
    if collect.exists():
        cs = json.loads(collect.read_text(encoding="utf-8"))
        ctx["n_candidates"] = cs["n_candidates"]
        for k in ("n_accept", "n_total", "rejects"):
            ctx.setdefault(k, cs[k])
    quality = config.RESULTS_DIR / "dataset_quality.json"
    ctx["quality"] = json.loads(quality.read_text(encoding="utf-8")) if quality.exists() else None
    conn = db.connect()
    ctx["db"] = db.summary(conn)
    ctx["feature_sets"] = db.list_feature_sets(conn)
    ctx["images"] = db.list_images(conn)
    conn.close()
    seg = config.RESULTS_DIR / "segmentation_stats.json"
    ctx["seg_stats"] = json.loads(seg.read_text(encoding="utf-8")) if seg.exists() else {}
    fa = config.RESULTS_DIR / "feature_analysis.json"
    ctx["feature_analysis"] = json.loads(fa.read_text(encoding="utf-8")) if fa.exists() else None
    ctx["index_meta"] = json.loads((config.RESULTS_DIR / "index_meta.json").read_text(encoding="utf-8"))
    ctx["eval"] = json.loads((config.RESULTS_DIR / "evaluation.json").read_text(encoding="utf-8"))
    qex = config.RESULTS_DIR / "query_examples"
    ctx["examples"] = json.loads((qex / "index.json").read_text(encoding="utf-8"))
    ctx["example_json"] = {e["stem"]: json.loads((qex / f"{e['stem']}.json").read_text(encoding="utf-8"))
                           for e in ctx["examples"]}
    ctx["example_txt"] = {e["stem"]: (qex / f"{e['stem']}.txt").read_text(encoding="utf-8") for e in ctx["examples"]}
    return ctx


def pct(x: float) -> str:
    return f"{100 * x:.1f}%".replace(".", ",")


def f3(x: float) -> str:
    return f"{x:.3f}".replace(".", ",")


# ---------------------------------------------------------------------------------------
# Cac phan cua bao cao
# ---------------------------------------------------------------------------------------
def cover(r: Report, ctx: dict, title: str = "BÁO CÁO BÀI TẬP LỚN", note: str = ""):
    """Bia theo mau PTIT: khung trang tri, logo, ten de tai, bang thong tin nhom."""
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.shared import Cm, Pt

    r.cover_frame(ASSETS / "cover_frame.jpg", 17.67, 24.13)

    def line(text, size, before=0, after=0, bold=True):
        para = r.p(text, bold=bold, align="center", size=size)
        para.paragraph_format.space_before, para.paragraph_format.space_after = Pt(before), Pt(after)
        para.paragraph_format.line_spacing = 1.0

    line("HỌC VIỆN CÔNG NGHỆ BƯU CHÍNH VIỄN THÔNG", 15, before=45, after=3)
    line("KHOA CÔNG NGHỆ THÔNG TIN", 13)
    logo = r.p(align="center")
    logo.paragraph_format.space_before = Pt(25)
    logo.add_run().add_picture(str(ASSETS / "ptit_logo.png"), width=Cm(3.6))
    line(title, 20, before=25, after=6)
    line("HỆ CƠ SỞ DỮ LIỆU ĐA PHƯƠNG TIỆN", 20, after=12)
    line("Đề tài: Xây dựng hệ CSDL lưu trữ và", 18, after=3)
    line("tìm kiếm ảnh cây thân gỗ theo nội dung", 18, after=3)
    if note:
        line(note, 14, before=20, after=20)
    rows = [("Giảng viên hướng dẫn", "TS. Nguyễn Đình Hóa"), ("Nhóm lớp:", GROUP["class_no"]),
            ("Nhóm:", GROUP["no"])]
    rows += [("Họ tên và mã sinh viên:" if i == 0 else "", f"{n} – {m}") for i, (n, m) in enumerate(GROUP["members"])]
    t = r.doc.add_table(rows=0, cols=2)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for col, w in zip(t._tbl.tblGrid.gridCol_lst, (5.6, 8.1)):
        col.w = Cm(w)
    for label, value in rows:
        cells = t.add_row().cells
        for cell, text, bold, w in ((cells[0], label, True, 5.6), (cells[1], f": {value}", False, 8.1)):
            cell.width = Cm(w)
            para = cell.paragraphs[0]
            para.paragraph_format.space_after = Pt(0)
            run = para.add_run(text)
            run.bold, run.font.size = bold, Pt(14)
    r.p()
    line("Hà Nội, 2026", 14, before=40, bold=False)
    r.page_break()


def toc(r: Report):
    r.h(1, "MỤC LỤC")
    items = [
        "1. Giới thiệu bài toán và phạm vi thực hiện",
        "2. Xây dựng bộ dữ liệu ảnh cây thân gỗ (Nội dung 1)",
        "    2.5. Định lượng điểm giống và khác nhau theo chi cây",
        "3. Các bộ đặc trưng nhận diện cây (Nội dung 2)",
        "    3.6. Đánh giá định lượng giá trị thông tin của các đặc trưng",
        "    3.7. Ví dụ minh hoạ: đặc trưng tìm sự tương đồng và sự khác biệt",
        "4. Trích rút đặc trưng và hệ CSDL quản trị đặc trưng (Nội dung 3)",
        "5. Hệ thống tìm kiếm ảnh tương đồng (Nội dung 4)",
        "    5.1. Sơ đồ khối, chức năng và dữ liệu vào/ra của từng khối; quy trình thực hiện",
        "    5.2. Minh hoạ kết quả trung gian của quá trình truy vấn",
        "    5.3. Lọc theo siêu dữ liệu và phản hồi liên quan",
        "    5.4. Đánh giá kết quả",
        "6. Demo hệ thống (Nội dung 5)",
        "7. Kết luận và hướng phát triển",
        "Phụ lục A. Cấu trúc mã nguồn và hướng dẫn chạy",
        "Phụ lục B. Trích danh sách nguồn ảnh",
    ]
    for it in items:
        r.p(it)
    r.page_break()


def sec_intro(r: Report, ctx: dict):
    r.h(1, "1. Giới thiệu bài toán và phạm vi thực hiện")
    r.h(2, "1.1. Bối cảnh")
    r.p("Khác với cơ sở dữ liệu truyền thống chủ yếu trả lời các truy vấn khớp chính xác trên thuộc tính có cấu "
        "trúc, hệ cơ sở dữ liệu đa phương tiện (MMDB) phải quản lý các đối tượng ảnh, âm thanh, video có kích thước "
        "lớn cùng với siêu dữ liệu mô tả và vector đặc trưng; truy vấn điển hình là tìm kiếm tương đồng ("
        "“tìm các ảnh giống ảnh này”) và kết quả được xếp hạng thay vì chỉ lọc bản ghi. Vì ngữ nghĩa của ảnh không "
        "được biểu diễn tường minh trong chuỗi byte, việc lưu trữ, lập chỉ mục và truy vấn phải kết hợp kỹ thuật cơ "
        "sở dữ liệu, xử lý tín hiệu và các kỹ thuật truy vấn theo chỉ mục.")
    r.p("Tra cứu ảnh dựa trên nội dung (Content-Based Image Retrieval, CBIR) đi theo hai giai đoạn: giai đoạn ngoại "
        "tuyến nhập ảnh, chuẩn hoá, trích rút đặc trưng và xây dựng chỉ mục; giai đoạn trực tuyến xử lý ảnh truy vấn "
        "theo cùng cách thức, so sánh tương đồng dựa trên đặc trưng, xếp hạng và trả về kết quả. Ba lựa chọn kỹ "
        "thuật cơ bản của một hệ CBIR là: thuộc tính mô tả (đặc trưng), thước đo khoảng cách và chiến lược cắt tỉa "
        "ứng viên.")
    r.h(2, "1.2. Yêu cầu của đề bài")
    r.numbered([
        "Xây dựng/sưu tầm bộ dữ liệu ít nhất 500 ảnh cây thân gỗ trưởng thành, cùng kích thước, mỗi ảnh gồm một cây "
        "hoàn chỉnh nằm giữa ảnh, chụp ngang, tỉ lệ khung hình của vật thể tương đồng; mô tả đặc điểm giống và khác "
        "nhau của các cây trong ảnh.",
        "Xây dựng một hoặc vài bộ đặc trưng để nhận diện cây, bao gồm các đặc trưng giúp tìm sự tương đồng và sự "
        "khác biệt; trình bày từng loại đặc trưng và giá trị thông tin của chúng.",
        "Triển khai thuật toán/công cụ trích rút đặc trưng và xây dựng hệ CSDL quản trị đặc trưng của toàn bộ ảnh.",
        "Triển khai hệ thống tìm kiếm ảnh tương đồng: đầu vào là một ảnh cây mới, đầu ra là 5 ảnh giống nhất xếp "
        "theo độ tương đồng giảm dần; trình bày sơ đồ khối, chức năng và dữ liệu vào/ra của từng khối, minh hoạ kết "
        "quả trung gian và đánh giá kết quả.",
        "Demo hệ thống.",
    ])
    r.h(2, "1.3. Phạm vi và công cụ")
    n_db = ctx["db"]["images"]
    r.p(f"Hệ thống được cài đặt hoàn chỉnh bằng Python 3.12 với các thư viện xử lý ảnh (OpenCV, scikit-image, "
        f"Pillow), tính toán (NumPy, SciPy), cơ sở dữ liệu quan hệ SQLite (thư viện chuẩn), suy diễn mạng nơ-ron "
        f"ONNX Runtime và giao diện demo Streamlit. Bộ dữ liệu sau khi sưu tầm, lọc và kiểm duyệt gồm {n_db} ảnh "
        f"trong CSDL và {len(ctx['queries'])} ảnh truy vấn thử được tách riêng (không nằm trong CSDL). Toàn bộ mã "
        f"nguồn, dữ liệu, CSDL đặc trưng và kết quả đánh giá được đóng gói trong một kho mã nguồn duy nhất, có thể "
        f"chạy lại từng bước bằng các script trong thư mục scripts/ (Phụ lục A).")
    r.table(["Thành phần", "Công nghệ / thư viện", "Vai trò"], [
        ["Sưu tầm ảnh", "MediaWiki API (Wikimedia Commons), urllib", "Duyệt category, lấy siêu dữ liệu, tải ảnh"],
        ["Tiền xử lý", "Pillow, NumPy, OpenCV (pHash)", "Chuẩn hoá kích thước, khử trùng lặp"],
        ["Phân đoạn", "SegFormer-b0 ADE20K (ONNX), OpenCV GrabCut, SciPy", "Tách vùng cây / nền"],
        ["Đặc trưng thủ công", "OpenCV, scikit-image", "Màu sắc, hình dạng, kết cấu/bố cục"],
        ["Đặc trưng sâu", "ONNX Runtime + MobileNetV2 (ImageNet)", "Embedding 1280 chiều"],
        ["CSDL đặc trưng", "SQLite (sqlite3)", "Bảng quan hệ + vector BLOB + chỉ mục"],
        ["Chỉ mục đa chiều", "PCA (SVD, NumPy), cKDTree (SciPy), K-means (NumPy)", "Cắt tỉa ứng viên"],
        ["Đánh giá & hình", "NumPy, Matplotlib", "P@5, mAP, so sánh backend, hình minh hoạ"],
        ["Demo", "Streamlit, CLI", "Giao diện tải ảnh và xem kết quả"],
        ["Báo cáo", "python-docx, LibreOffice", "Sinh docx/pdf tự động từ kết quả"],
    ], widths=[3.5, 6.0, 6.5], caption="Công nghệ sử dụng")


def sec_dataset(r: Report, ctx: dict, seg_ref: str = "mục 4.2"):
    rows = ctx["manifest"]
    imgs = ctx["images"]
    n_db = ctx["db"]["images"]
    r.h(1, "2. Xây dựng bộ dữ liệu ảnh cây thân gỗ (Nội dung 1)")
    r.h(2, "2.1. Tiêu chí của bộ dữ liệu")
    r.bullets([
        ("Đối tượng: ", "cây thân gỗ trưởng thành (cây gỗ lớn, cây lá rộng hoặc lá kim), loại trừ cây cọ/dừa "
                        "(không phải cây thân gỗ thực thụ), cây bụi, cây non và tranh vẽ/ảnh nghệ thuật."),
        ("Bố cục: ", "mỗi ảnh chứa đúng một cây hoàn chỉnh (thấy cả thân và toàn bộ tán, tán không bị khung hình "
                     "cắt), cây là chủ thể chính nằm gần giữa ảnh và đủ lớn (cao ít nhất khoảng 1/4 chiều cao ảnh). "
                     "Đây là tiêu chí dùng khi sưu tầm và kiểm duyệt; mức đáp ứng thực tế được đo lại ở mục 2.6."),
        ("Góc chụp: ", "chụp ngang tầm mắt từ phía bên (không chụp từ trên cao, không ngước từ gốc, không cận cảnh "
                       "vỏ/lá)."),
        ("Định dạng lưu trữ: ", f"JPEG, {config.IMAGE_SIZE}×{config.IMAGE_SIZE} điểm ảnh, không gian màu RGB 8 bit, "
                                f"chất lượng nén {config.JPEG_QUALITY}; ảnh gốc được thu nhỏ sao cho cạnh ngắn bằng "
                                f"{config.IMAGE_SIZE} rồi cắt giữa (center-crop) thành hình vuông, nên mọi ảnh có cùng "
                                "tỉ lệ khung hình 1:1. Với ảnh gốc dạng dọc, phép cắt giữa bỏ đi một phần phía trên "
                                "và phía dưới nên ngọn cây có thể bị cắt (mục 2.6)."),
        ("Tách nền: ", "ảnh lưu trong CSDL chỉ còn cây trên nền trắng (thư mục data/images_nobg); ảnh chuẩn hoá còn "
                       "nền (data/images) chỉ là dữ liệu trung gian để tách nền. Ảnh truy vấn được tách nền theo "
                       "đúng cách đó trước khi so sánh."),
        ("Siêu dữ liệu đi kèm: ", "tên file, kích thước, mã băm SHA-1, tiêu đề và đường dẫn nguồn, tác giả, giấy "
                                  "phép, chi (genus) và nhóm hình thái (lá rộng/lá kim) nếu xác định được từ category."),
    ])
    r.h(2, "2.2. Nguồn và quy trình sưu tầm")
    r.p(f"Ảnh được sưu tầm tự động từ kho ảnh mở Wikimedia Commons thông qua MediaWiki API [{REF['commons']}] (module "
        "src/treedb/collect.py). Điểm xuất phát là các category về “cây mọc đơn lẻ” (Solitary trees) vì đây là "
        "những bức ảnh có đúng bố cục một cây hoàn chỉnh giữa khung hình: các category theo loài (Solitary Quercus "
        "robur, Solitary Betula pendula, Solitary Pinus sylvestris, Solitary Juglans regia, Solitary Alnus glutinosa, "
        "Solitary Populus alba…), category ảnh chất lượng (Quality images of solitary trees), category tổng (Solitary "
        "trees) và các category theo quốc gia (Solitary trees by country, duyệt sâu 2 mức). Với mỗi file, hệ thống "
        "lấy kích thước gốc, kiểu MIME, tác giả, giấy phép và danh sách category; chi (genus) của cây được nhận diện "
        "bằng biểu thức chính quy trên tên category/tiêu đề dựa trên danh mục hơn 80 chi cây thân gỗ phổ biến.")
    steps = [
        f"Duyệt category → {ctx['n_candidates'] or '…'} file ứng viên.",
        "Lọc theo quy tắc: MIME là JPEG/PNG; cạnh ngắn ≥ 640 px; tỉ lệ rộng/cao trong [0,65; 1,6]; loại các tiêu "
        "đề/category chứa từ khoá không phù hợp (map, diagram, leaf, bark, trunk, detail, flower, aerial, panorama, "
        "forest, avenue, bonsai, painting, palm…); loại cây cọ."
        + (f" Kết quả: chấp nhận {ctx['n_accept']}/{ctx['n_total']} file; số file bị loại theo lý do: "
           + "; ".join(f"{REJECT_VI.get(k, k)} {v}" for k, v in ctx["rejects"].items()) + "."
           if ctx.get("rejects") else ""),
        "Sắp xếp ưu tiên nguồn “thuần” (category cây đơn lẻ theo loài → ảnh chất lượng → cây đơn lẻ chung/theo "
        f"quốc gia) và tải tối đa 1 000 ảnh ở độ rộng 1 024 px → {ctx['n_raw'] or '…'} ảnh thô tải thành công.",
        f"Chuẩn hoá {config.IMAGE_SIZE}×{config.IMAGE_SIZE}; khử trùng lặp bằng perceptual hash [{REF['phash']}] "
        "(DCT 8×8 của ảnh xám 32×32, khoảng cách Hamming ≤ 6)"
        + (f" → loại {ctx['n_dedup_removed']} ảnh trùng lặp hoặc không đọc được." if ctx.get("n_dedup_removed")
           is not None else "."),
        f"Kiểm duyệt thủ công bằng mắt toàn bộ ảnh trên các bảng ghép 30 ảnh (contact sheet): loại "
        f"{len(ctx['manual_excluded'])} ảnh không đạt tiêu chí bố cục (tán bị cắt, cây quá nhỏ/xa, nhiều cây, cận "
        "cảnh, chủ thể là công trình/người, rừng ngập mặn…). Danh sách loại được lưu theo tiêu đề nguồn trong "
        "data/manual_exclude.csv để quy trình có thể tái lập.",
        f"Tách {len(ctx['queries'])} ảnh có nhãn chi làm ảnh truy vấn thử (data/queries, không đưa vào CSDL).",
        f"Tách nền từng ảnh ({seg_ref}) rồi qua cổng kiểm soát chất lượng tự động: chỉ nhận ảnh tìm thấy cây, có tỉ "
        f"lệ vùng cây trong [4%, 90%] và tâm vùng cây lệch tâm ảnh không quá 30% mỗi trục → loại thêm "
        f"{len(ctx['gate_excluded'])} ảnh.",
        f"Kết quả: {n_db} ảnh đã tách nền trong CSDL (đạt yêu cầu ≥ {config.MIN_IMAGES} ảnh).",
    ]
    r.numbered(steps)
    if ctx.get("n_raw") and ctx.get("n_dedup_removed") is not None:
        n1 = ctx["n_raw"] - ctx["n_manual_matched"]
        n2 = n1 - ctx["n_dedup_removed"]
        n3 = n2 - len(ctx["queries"])
        r.p(f"Số ảnh qua từng bước được tổng hợp ở Bảng {r.tab_no + 1}; mỗi bước chỉ loại các ảnh còn lại sau bước trước, nên "
            "các con số cộng trừ khớp nhau tới đúng số ảnh trong CSDL. Số ảnh trùng lặp và số ảnh lỗi đọc ở bước "
            "khử trùng lặp không tách riêng được vì nhật ký lần chạy gốc không được lưu.")
        r.table(["Bước", "Số ảnh bị loại / tách ra", "Số ảnh còn lại"], [
            ["Ảnh thô tải về (data/raw_manifest.csv)", "", str(ctx["n_raw"])],
            ["Kiểm duyệt thủ công (data/manual_exclude.csv)", f"−{ctx['n_manual_matched']}", str(n1)],
            ["Chuẩn hoá + khử trùng lặp (trùng lặp hoặc lỗi đọc)", f"−{ctx['n_dedup_removed']}", str(n2)],
            ["Tách ảnh truy vấn thử (data/queries)", f"−{len(ctx['queries'])}", f"{n3} (data/images)"],
            ["Cổng kiểm soát chất lượng sau tách nền", f"−{len(ctx['gate_excluded'])}",
             f"{n3 - len(ctx['gate_excluded'])} (CSDL)"],
        ], widths=[8.5, 3.5, 4.0], caption="Số ảnh qua từng bước xây dựng bộ dữ liệu", size=10.5,
            align_center_cols={1, 2})
    r.p(f"Các ảnh minh hoạ trong báo cáo (ảnh mẫu ở Hình {r.fig_no + 1}, ví dụ tách nền và ví dụ so sánh ba ảnh) được chọn trong "
        "các ảnh tách nền sạch: qua kiểm tra tự động (src/treedb/quality.py: cây không chạm mép ảnh, không dính dải "
        "nền ở gốc, chỉ gồm một vùng liền, không phải ảnh đen trắng) rồi duyệt lại bằng mắt. Các ảnh tách nền "
        "chưa tốt vẫn nằm trong CSDL và được nêu ở mục 2.6.")
    r.figure(FIG / "01_dataset_samples.png", "Một số ảnh tiêu biểu trong CSDL sau chuẩn hoá và tách nền (ảnh tách "
             "nền sạch được chọn để minh hoạ; nhãn chi nếu có)", 16)

    r.h(2, "2.3. Thống kê bộ dữ liệu")
    groups = Counter(i.get("group_label") or "unknown" for i in imgs)
    genus = Counter(i.get("genus") or "" for i in imgs)
    lic = Counter(i.get("license") or "" for i in imgs)
    ow = [int(r_["orig_width"]) for r_ in rows if r_.get("orig_width")]
    oh = [int(r_["orig_height"]) for r_ in rows if r_.get("orig_height")]
    r.table(["Chỉ tiêu", "Giá trị"], [
        ["Số ảnh trong CSDL", str(n_db)],
        ["Số ảnh truy vấn thử (ngoài CSDL)", str(len(ctx["queries"]))],
        ["Kích thước lưu trữ", f"{config.IMAGE_SIZE}×{config.IMAGE_SIZE}, JPEG, RGB, đã tách nền (nền trắng)"],
        ["Dung lượng trung bình / ảnh", f"{_avg_kb(config.NOBG_DIR):.0f} KB (đã tách nền); "
                                        f"{sum(int(x['file_size']) for x in rows) / len(rows) / 1024:.0f} KB (trước tách nền)"],
        ["Kích thước ảnh gốc (rộng × cao)", f"{min(ow)}–{max(ow)} × {min(oh)}–{max(oh)} px"],
        ["Nhóm hình thái", ", ".join(f"{GROUP_VI.get(k, k)}: {v}" for k, v in groups.most_common())],
        ["Số ảnh có nhãn chi (genus)", f"{sum(v for k, v in genus.items() if k)} ({len([k for k in genus if k])} chi)"],
        ["Giấy phép", f"{len(lic)} loại giấy phép mở, chi tiết ở Bảng {r.tab_no + 3}"],
    ], widths=[6, 10], caption="Thống kê tổng quan bộ dữ liệu")
    top = [[g, str(c), "lá kim" if g in ("Pinus", "Picea", "Abies", "Larix", "Cedrus", "Juniperus", "Taxus")
            else "lá rộng"] for g, c in genus.most_common(12) if g]
    r.table(["Chi (genus)", "Số ảnh", "Nhóm"], top, widths=[5, 3, 4], caption="Các chi có nhiều ảnh nhất",
            align_center_cols={1, 2})
    lic_rows = [[k or "(không rõ)", str(v), pct(v / n_db)] for k, v in lic.most_common()]
    half = (len(lic_rows) + 1) // 2      # hai nua canh nhau cho gon
    left, right = lic_rows[:half], lic_rows[half:] + [["", "", ""]] * (half - len(lic_rows[half:]))
    r.table(["Giấy phép", "Số ảnh", "Tỉ lệ", "Giấy phép", "Số ảnh", "Tỉ lệ"],
            [a + b for a, b in zip(left, right)] + [["Tổng cộng", str(sum(lic.values())), "100%", "", "", ""]],
            widths=[3.6, 1.6, 2.0, 3.6, 1.6, 2.0], caption="Số ảnh theo giấy phép (đầy đủ mọi loại)", size=10,
            align_center_cols={1, 2, 4, 5})
    lab = (ctx.get("quality") or {}).get("labels")
    if lab:
        n_lab = sum(v for k, v in genus.items() if k)
        r.rich([("Độ tin cậy của nhãn chi. ", {"bold": True}), (f"Nhãn chi được gán tự động, không kiểm tra lại bằng tay: hệ thống tìm tên các "
            f"chi cây thân gỗ (biểu thức chính quy) trong danh sách category và tiêu đề của file trên Wikimedia "
            f"Commons rồi lấy chi xuất hiện nhiều nhất. Bảng {r.tab_no + 1} phân loại {n_lab} nhãn theo nguồn gốc. Nhãn từ "
            "category “Solitary <chi>” đáng tin nhất vì category này do cộng đồng Commons phân loại theo loài; nhãn từ "
            "category khác có thể sai khi category nói về địa điểm, nhóm cây hay một cây khác trong ảnh; nhãn chỉ "
            f"dựa vào tên file ít tin cậy nhất. Có {lab['ambiguous']} ảnh mà văn bản nguồn nhắc tới nhiều chi khác nhau. "
            f"{n_db - n_lab} ảnh còn lại không xác định được chi. Vì vậy nhãn chi chỉ dùng để đánh giá đặc trưng và "
            "kết quả tìm kiếm (không dùng khi tìm kiếm), và các chỉ số đánh giá cần được hiểu là có sai số do nhãn.", {})])
        r.table(["Nguồn gốc nhãn chi", "Số ảnh", "Tỉ lệ", "Độ tin cậy"], [
            ["Category “Solitary <chi>” (phân loại theo loài)", str(lab["solitary_category"]),
             pct(lab["solitary_category"] / n_lab), "Cao"],
            ["Category khác có chứa tên chi", str(lab["other_category"]), pct(lab["other_category"] / n_lab),
             "Trung bình"],
            ["Chỉ khớp tên chi trong tên file", str(lab["title_only"]), pct(lab["title_only"] / n_lab), "Thấp"],
            ["Tổng số ảnh có nhãn", str(n_lab), "100%", ""],
        ], widths=[8.0, 2.2, 2.4, 3.4], caption="Nguồn gốc và độ tin cậy của nhãn chi tự động", size=10.5,
            align_center_cols={1, 2, 3})
    r.figure(FIG / "02_dataset_stats.png", "Phân bố một số thuộc tính bậc thấp trên toàn bộ dữ liệu: sắc độ, độ "
             "bão hoà, độ sáng trung bình của vùng cây; tỉ lệ vùng cây; tỉ lệ cao/rộng; số ảnh theo nhóm", 16)

    r.h(2, "2.4. Đặc điểm giống nhau và khác nhau của các cây trong ảnh")
    cov = [i["fg_coverage"] for i in imgs if i.get("fg_coverage")]
    cov_med = sorted(cov)[len(cov) // 2] if cov else 0
    r.p("Điểm giống nhau (là cơ sở để các đặc trưng “tìm sự tương đồng” hoạt động):", bold=True)
    r.bullets([
        "Phần lớn ảnh gốc có bố cục ba tầng: phần trên là bầu trời (xanh lam, trắng xám hoặc ánh hoàng hôn), phần "
        "giữa là tán cây, phần dưới là mặt đất (cỏ, ruộng, cát, tuyết). Ngoại lệ là ảnh có mặt nước, núi hay công "
        "trình ở nền, ảnh ngược sáng và ảnh đen trắng. Cây thường là thành phần liên thông lớn nhất và nằm gần tâm "
        f"ảnh; vùng cây chiếm trung vị khoảng {pct(cov_med)} diện tích ảnh. Sau khi tách nền chỉ còn tầng giữa "
        "(cây) trên nền trắng.",
        "Trục chính của cây thường gần thẳng đứng, thân ở dưới nhỏ hơn tán ở trên nên profile bề rộng theo chiều "
        "cao thường có dạng “rộng ở giữa/trên, hẹp ở gốc” (cây nghiêng do gió hoặc mọc trên sườn dốc là ngoại lệ).",
        "Màu chủ đạo của vật thể thuộc dải xanh lục – nâu – xám; màu nền thuộc dải xanh lam – trắng (trời) và "
        "xanh lục – vàng – nâu (đất). Vì vậy biểu đồ màu toàn ảnh của các ảnh gốc khá giống nhau (nền lấn át màu "
        "của cây); đây là lý do ảnh được tách nền trước khi lưu và trích rút đặc trưng.",
        "Tán cây có kết cấu (texture) không đều, nhiều cạnh nhỏ theo mọi hướng, khác hẳn vùng trời phẳng và vùng "
        "đất tương đối mịn.",
    ])
    r.p("Điểm khác nhau (là cơ sở để các đặc trưng “tìm sự khác biệt” hoạt động):", bold=True)
    r.bullets([
        ("Loài/chi → hình dạng tán: ", _crown_shape_text(ctx.get("feature_analysis"))),
        ("Mùa và trạng thái lá: ", "lá xanh mùa hè, vàng/cam mùa thu, trụi lá mùa đông, phủ tuyết/sương giá; "
                                   "sắc độ (H) và độ bão hoà (S) của vùng cây thay đổi mạnh; cây trụi lá có mật "
                                   "độ cạnh và LBP đặc trưng khác cây có lá."),
        ("Nhóm lá kim / lá rộng: ", "tán lá kim đậm, xanh sẫm, kết cấu mịn và hình nón/không đối xứng; lá rộng "
                                    "sáng hơn, kết cấu thô, tán tròn."),
        ("Bối cảnh và ánh sáng: ", "đồng cỏ, ruộng hoa cải vàng, hoang mạc, tuyết, bờ biển, ngược sáng "
                                   "(silhouette), ảnh đen trắng; sau khi tách nền, bối cảnh chỉ còn ảnh hưởng gián "
                                   "tiếp qua ánh sáng trên tán (độ sáng V, độ tương phản)."),
        ("Khoảng cách chụp: ", f"tỉ lệ vùng cây dao động từ {pct(min(cov)) if cov else '…'} đến "
                               f"{pct(max(cov)) if cov else '…'}, tức cùng một loài có thể xuất hiện với kích "
                               "thước khác nhau trong khung; các đặc trưng hình dạng được chuẩn hoá theo hình chữ "
                               "nhật cơ bản nên giảm được, nhưng không loại hết, ảnh hưởng này (mục 2.6)."),
    ])

    if ctx.get("feature_analysis"):
        sec_quant_dataset(r, ctx["feature_analysis"], "2.5")
    if ctx.get("quality"):
        sec_dataset_quality(r, ctx, "2.6", seg_ref)


def _crown_shape_text(fa: dict | None) -> str:
    """Khac biet dang tan giua cac chi, theo so do trung binh (khong khang dinh theo cam tinh)."""
    tail = (" Thông (Pinus) thường có tán không đối xứng, thân lộ dài; keo (Acacia/Vachellia) có tán phẳng hình ô. "
            "Khác biệt này thể hiện ở tỉ lệ cao/rộng, tâm sai, solidity, moment Hu, lưới 8×8 và profile bề rộng, "
            "nhưng phân bố của các chi chồng lấn nhau nhiều (mục 2.5).")
    if not fa:
        return tail.strip()
    pg = fa["per_genus"]
    asp = {g: pg[g]["Tỉ lệ cao/rộng (HCN cơ bản)"][0] for g in fa["genera"]}
    tall, wide = sorted(asp, key=asp.get)[-2:][::-1], sorted(asp, key=asp.get)[:2]
    f2 = lambda v: f"{v:.2f}".replace(".", ",")  # noqa: E731
    return (f"theo số đo trung bình, {' và '.join(tall)} có tán cao nhất so với bề rộng (tỉ lệ cao/rộng "
            f"{'; '.join(f2(asp[g]) for g in tall)}), còn {' và '.join(wide)} có tán rộng nhất "
            f"({'; '.join(f2(asp[g]) for g in wide)}).{tail}")


def sec_dataset_quality(r: Report, ctx: dict, num: str, seg_ref: str):
    """Muc do dap ung tieu chi bo cuc (do tren mat na vung cay) va cac han che cua bo du lieu."""
    q, imgs = ctx["quality"], ctx["images"]
    n, hp, th = q["n"], q["height_pct"], q["thresholds"]
    cov = sorted(i["fg_coverage"] for i in imgs if i.get("fg_coverage"))
    land = n - q["portrait"]
    r.h(2, f"{num}. Mức đáp ứng tiêu chí bố cục và các hạn chế của bộ dữ liệu")
    r.p("Để kiểm tra lại các tiêu chí ở mục 2.1, nhóm tính mặt nạ hình bao của cây (SegFormer, như ở bước tách nền) "
        "trên ảnh đã chuẩn hoá của từng ảnh trong CSDL rồi đo: tỉ lệ chiều dài mép trên của ảnh bị vùng cây chạm "
        f"vào (vượt {pct(th['top_cut'])} được coi là tán chạm hoặc bị cắt ở đỉnh), chiều cao khung bao của cây so với "
        "chiều cao ảnh, tỉ lệ diện tích vùng cây và độ bão hoà màu trung bình (script scripts/analyze_dataset.py, kết "
        "quả trong results/dataset_quality.json). Các ngưỡng này do nhóm chọn; số ảnh chạm mép là ước lượng tự động, "
        "có thể đếm thừa khi mặt nạ dính vào hàng cây ở nền phía sau.")
    r.table(["Tiêu chí (mục 2.1)", "Kết quả đo trên CSDL", "Đánh giá"], [
        ["Cùng kích thước", f"{n}/{n} ảnh {config.IMAGE_SIZE}×{config.IMAGE_SIZE}, JPEG", "Đạt"],
        ["Cây nằm giữa ảnh", "Tâm vùng cây lệch tâm ảnh ≤ 30% mỗi trục (cổng kiểm soát chất lượng)",
         "Đạt theo ngưỡng"],
        ["Cây hoàn chỉnh, tán không bị cắt", f"{q['crown_cut_top']}/{n} ảnh ({pct(q['crown_cut_top'] / n)}) có vùng "
         f"cây chạm mép trên; ảnh gốc dọc: {q['crown_cut_top_portrait']}/{q['portrait']} "
         f"({pct(q['crown_cut_top_portrait'] / q['portrait'])}), ảnh gốc ngang: {q['crown_cut_top_landscape']}/{land} "
         f"({pct(q['crown_cut_top_landscape'] / land)})", "Chưa đạt hoàn toàn"],
        ["Cây đủ lớn (cao ≥ 1/4 ảnh)", f"{q['small_tree']} ảnh cây thấp hơn 1/4 chiều cao ảnh, "
         f"{q['below_third']} ảnh thấp hơn 1/3", "Gần đạt"],
        ["Tỉ lệ vật trong khung tương đồng", f"Chiều cao cây / chiều cao ảnh: trung vị {pct(hp['50'])}, 50% số ảnh "
         f"trong {pct(hp['25'])}–{pct(hp['75'])}, 90% trong {pct(hp['5'])}–{pct(hp['95'])}; diện tích vùng cây "
         f"{pct(cov[0])}–{pct(cov[-1])}", "Chưa đồng đều"],
    ], widths=[4.2, 8.6, 3.2], caption="Mức đáp ứng các tiêu chí bố cục của bộ dữ liệu", size=10)
    r.p("Các hạn chế còn lại của bộ dữ liệu:", bold=True)
    r.bullets([
        ("Tán bị cắt và kích thước cây không đồng đều: ", "nguyên nhân chính là phép cắt giữa ảnh gốc về hình "
         "vuông (ảnh gốc dọc mất phần trên) và khoảng cách chụp khác nhau giữa các ảnh. Hướng khắc phục: cắt khung "
         "vuông quanh khung bao của cây có chừa lề (thay cho cắt giữa) để cây luôn trọn vẹn và chiếm tỉ lệ khung hình "
         "gần như nhau, đồng thời loại hoặc thay các ảnh cây quá nhỏ."),
        ("Nhiều ảnh trong cùng một loạt chụp: ", f"một số tác giả đóng góp cả loạt ảnh cùng nơi chụp, đôi khi chính "
         f"một cây ở các thời điểm khác nhau; {pct(q['same_author_nn'])} số ảnh có ảnh giống nhất (theo embedding "
         "sâu) là ảnh cùng tác giả. Khử trùng lặp bằng perceptual hash chỉ loại được ảnh gần như giống hệt, nên các "
         "chỉ số đánh giá dựa trên ảnh gần nhất được báo cáo thêm ở dạng loại ảnh cùng tác giả (phần đánh giá giá trị "
         "thông tin của đặc trưng)."),
        ("Nhãn chi tự động và mất cân bằng: ", "xem mục 2.3; nhãn chưa được kiểm tra bằng tay và số ảnh giữa các chi "
         "chênh lệch lớn."),
        ("Điều kiện chụp: ", f"{q['grayscale']} ảnh đen trắng hoặc gần đơn sắc (độ bão hoà trung bình dưới "
         f"{pct(th['gray_saturation'])}) nên đặc trưng màu gần như không có tác dụng; nhiều ảnh ngược sáng, sương mù "
         "hoặc đã chỉnh màu nghệ thuật."),
        ("Chất lượng tách nền: ", "một số ảnh còn sót hàng cây bụi hoặc hàng cây ở chân trời dính liền gốc cây, và "
         f"ở vài ảnh cây quá nhỏ hoặc cây chết khô, mặt nạ giữ lại thảm cây bụi thay vì cây chính ({seg_ref})."),
    ])
    r.figure(FIG / "18_dataset_limitations.png", "Ví dụ hạn chế (ảnh đã tách nền lưu trong CSDL): tán bị cắt ở ảnh gốc "
             "dọc (trên), cây nhỏ trong khung (giữa), loạt ảnh cùng tác giả, cùng nơi chụp (dưới)", 15.5)


def sec_features(r: Report, ctx: dict, seg_ref: str = "mục 4.2", with_analysis: bool = True):
    fs = {f["set_name"]: f for f in ctx["feature_sets"]}
    r.h(1, "3. Các bộ đặc trưng nhận diện cây (Nội dung 2)")
    r.h(2, "3.1. Định hướng thiết kế")
    r.p(f"Theo lý thuyết truy vấn ảnh dựa trên nội dung [{REF['slides']}], ảnh được mô tả bằng các thuộc tính bậc thấp: màu sắc "
        "của vật thể, hình dạng/kích thước vật thể, và bố cục/kết cấu (độ thô, độ tương phản, hướng "
        "sắp xếp của các nét). Mỗi loại thuộc tính bắt được một khía cạnh khác nhau của sự giống/khác, nên hệ "
        "thống xây dựng ba bộ đặc trưng thủ công tương ứng và bổ sung một bộ đặc trưng ngữ nghĩa bậc cao "
        "(embedding từ mạng nơ-ron tích chập) để thu hẹp “khoảng cách ngữ nghĩa”. Các bộ được lưu trữ riêng, có "
        "độ đo khoảng cách riêng và được kết hợp theo trọng số khi truy vấn. Mọi đặc trưng đều được tính trên "
        "ảnh đã tách nền (cây trên nền trắng): bộ màu chỉ đếm các điểm ảnh cây; bộ hình dạng dùng mặt nạ hình bao "
        "của cây; bộ kết cấu lấy thống kê tại các điểm ảnh cây (LBP, hướng cạnh, Tamura) nhưng GLCM tính trên cả "
        "khung bao của cây và DCT tính trên toàn ảnh, nên hai khối này có chứa nền trắng (mục 3.4); embedding chạy "
        "trên toàn ảnh đã tách nền.")
    r.table(["Bộ đặc trưng", "Số chiều", "Độ đo", "Trả lời câu hỏi", "Tìm tương đồng", "Tìm khác biệt"], [
        ["1. Màu sắc", str(fs["color"]["dim"]), "L1", "Cây có màu gì, phân bố ở đâu trên tán?",
         "Cùng mùa, cùng loại lá", "Lá xanh ↔ vàng ↔ trụi lá; lá kim sẫm ↔ lá rộng sáng"],
        ["2. Hình dạng", str(fs["shape"]["dim"]), "L2 (z-score)", "Tán cây hình gì, thân dài ngắn?",
         "Cùng chi (tán tròn / cao hẹp / hình ô)", "Tỉ lệ cao/rộng, tâm sai, độ lõm tán"],
        ["3. Kết cấu / bố cục", str(fs["texture"]["dim"]), "L2 (z-score)", "Tán mịn hay thô, nét hướng nào?",
         "Lá kim ↔ lá kim; trụi lá ↔ trụi lá", "Độ thô, mật độ cạnh, năng lượng DCT"],
        ["4. Embedding sâu", str(fs.get("deep", {}).get("dim", "—")), "cosine",
         "Ảnh “trông giống” ảnh nào về ngữ nghĩa?", "Khái quát hoá loài, dáng cây", "Dáng tán, cấu trúc cành"],
    ], widths=[3.0, 1.6, 2.2, 3.4, 3.0, 3.0], caption="Tổng quan các bộ đặc trưng", size=9.5)
    r.figure(FIG / "05_feature_sets.png", "Cấu trúc các khối trong từng bộ đặc trưng lưu trong CSDL", 15)

    r.h(2, f"3.2. Bộ đặc trưng 1 – Màu sắc ({fs['color']['dim']} chiều, độ đo L1)")
    r.p("Không gian màu HSV được chọn thay cho RGB vì H (sắc độ) tách biệt “màu gì” khỏi độ sáng, ít phụ thuộc "
        "thiết bị và điều kiện chiếu sáng. Mỗi kênh được lượng tử hoá thành m mức, tổng số ô màu n = 8×3×3 = 72 "
        f"(H chia mịn hơn vì mang nhiều thông tin nhất). Biểu đồ tần suất [{REF['swain']}] H(M) = [h1, …, hn] với hj là số điểm ảnh "
        "thuộc ô màu j, được chuẩn hoá L1 (Σhj = 1) để không phụ thuộc số điểm ảnh. Vì ảnh đã tách nền, mọi biểu "
        "đồ chỉ đếm các điểm ảnh cây: nếu đếm cả nền trắng thì ô màu trắng sẽ chiếm phần lớn biểu đồ và lấn át màu "
        "của cây (hiệu ứng che mặt). Bộ màu gồm 5 khối, trong đó hsv_cum và pwh là hai kỹ thuật nâng cao khắc phục việc hai màu gần nhau rơi vào hai ô khác nhau:")
    r.table(["Khối", "Chiều", "Cách tính", "Giá trị thông tin"], [
        ["hsv_fg", "72", "Biểu đồ HSV 8×3×3 trên các điểm ảnh cây", "Màu tổng thể của cây (lá xanh/vàng/nâu, "
                                                                     "trụi lá, lá kim sẫm) – tìm cây cùng mùa, "
                                                                     "cùng loại lá"],
        ["hsv_grid", "144", "Chia hộp bao của cây thành lưới 3×3, mỗi vùng biểu đồ 4×2×2 = 16 ô (chỉ điểm ảnh cây)",
         "Quan hệ không gian của màu trên cây: ngọn ↔ thân, rìa trái ↔ phải; phân biệt cây cùng tổng màu nhưng "
         "bố trí khác (thân nâu lộ dài, tán sáng ở ngọn…)"],
        ["hsv_cum", "72", "Biểu đồ tần suất luỹ tích của vùng cây [" + REF["stricker"] + "]: ch(i) = h(1) + h(2) "
                          "+ … + h(i), chia cho 72",
         "Hai màu lân cận không còn bị coi là khác hẳn: lệch một ô chỉ làm thay đổi ít giá trị luỹ tích; nhược "
         "điểm là phụ thuộc thứ tự sắp xếp các ô màu"],
        ["pwh", "72", "Biểu đồ theo trọng số (PWH) [" + REF["pwh"] + "]: 72 màu đại diện = tâm các ô HSV; mỗi điểm "
                      "ảnh cây góp trọng số tỉ lệ nghịch với khoảng cách CIE Lab tới 4 màu đại diện gần nhất",
         "Mô phỏng cảm nhận màu của mắt người, bền với nhiễu và dao động độ sáng"],
        ["moments", "9", f"Trung bình, độ lệch chuẩn, độ lệch (skewness) của H, S, V trên vùng cây [{REF['stricker']}]",
         "Mô tả gọn phân bố màu; bền với nhiễu lượng tử hoá (hai màu gần nhau rơi vào hai ô khác nhau)"],
    ], widths=[2.3, 1.3, 5.2, 7.2], caption="Các khối của bộ đặc trưng màu sắc", size=9.5)
    _color_formulas(r)
    _color_distance(r, ctx.get("feature_analysis"))

    r.h(2, "3.3. Bộ đặc trưng 2 – Hình dạng tán/thân cây (113 chiều, độ đo L2)")
    r.p(f"Đặc trưng hình dạng được tính trên mặt nạ nhị phân của vật thể ({seg_ref}) và được thiết kế để ít phụ thuộc "
        "vào vị trí, kích thước và (một phần) góc quay của cây trong ảnh:")
    r.table(["Khối", "Chiều", "Cách tính", "Giá trị thông tin"], [
        ["region", "10", "Diện tích tương đối; tỉ lệ cao/rộng của hình chữ nhật cơ bản; extent (diện tích/hình "
                         "chữ nhật); solidity (diện tích/bao lồi); tâm sai; độ dài trục chính, trục phụ; hướng trục "
                         "chính; độ lệch tâm (dx, dy)",
         "Các thước đo hình dạng cơ bản: tán cao hẹp (đoạn, bạch dương) ↔ tán tròn rộng (sồi, óc chó); tán đặc ↔ "
         "tán thưa/lõm (cây trụi lá có solidity thấp)"],
        ["hu", "7", f"7 moment bất biến Hu [{REF['hu']}], lấy −sign·log10|φ|", "Bất biến với tịnh tiến, tỉ lệ và "
                                                                              "xoay; mô tả phân bố khối lượng của hình"],
        ["grid", "64", "Đặt lưới 8×8 lên hình chữ nhật cơ bản, ô = 1 nếu > 15% diện tích ô là vật thể (chuẩn hoá "
                       "thước đo về cùng kích thước)", "Chuỗi nhị phân mô tả hình thể; so sánh trực tiếp dáng cây: "
                                                       "tán tròn, tán hình nón, thân dài ở dưới…"],
        ["fourier", "16", f"Đường bao ngoài lấy mẫu 128 điểm; biến đổi Fourier [{REF['fourier']}]; bỏ F0 (tịnh "
                          "tiến), chia F1 (tỉ lệ), lấy biên độ (bất biến xoay) của 16 hệ số tiếp theo",
         "Mô tả độ gồ ghề/độ đối xứng của đường viền tán ở nhiều tần số"],
        ["profile", "16", "Chia hình chữ nhật cơ bản thành 16 dải ngang từ đỉnh xuống gốc, mỗi dải = tỉ lệ bề rộng "
                          "bị vật thể chiếm", "“Chữ ký” dáng cây theo chiều cao: nơi tán rộng nhất, độ dài thân "
                                              "lộ, tán hình ô (rộng trên) hay hình nón (rộng dưới)"],
    ], widths=[2.0, 1.2, 6.3, 6.5], caption="Các khối của bộ đặc trưng hình dạng", size=9.5)
    _shape_formulas(r)

    r.h(2, "3.4. Bộ đặc trưng 3 – Kết cấu và bố cục (85 chiều, độ đo L2)")
    r.table(["Khối", "Chiều", "Cách tính", "Giá trị thông tin"], [
        ["glcm", "10", f"Ma trận đồng xuất hiện mức xám [{REF['glcm']}] (32 mức, khoảng cách 1 và 3, trung bình 4 "
                       "hướng) trên toàn bộ khung bao của cây, gồm cả nền trắng bên trong khung bao: contrast, "
                       "dissimilarity, homogeneity, energy, correlation",
         "Độ thô/mịn và độ tương phản của tán; phần nền trắng xen giữa cành cũng góp vào (tán thưa nhiều khe hở "
         "↔ tán đặc)"],
        ["lbp", "28", f"Biểu đồ Local Binary Pattern đồng nhất [{REF['lbp']}] (P=8,R=1: 10 ô; P=16,R=2: 18 ô), "
                      "đếm tại các điểm ảnh cây (điểm sát viền có lân cận là nền trắng)",
         "Mẫu vi kết cấu cục bộ, bất biến với thay đổi độ sáng đơn điệu; phân biệt lá, cành trụi, tuyết phủ"],
        ["edge", "9", "Gradient Sobel tính trên khung bao; biểu đồ 8 hướng (trọng số biên độ) và mật độ cạnh lấy "
                      "tại các điểm ảnh cây, gồm cả cạnh giữa cây và nền trắng ở viền",
         "Hướng sắp xếp các nét (cành thẳng đứng của cây trụi lá ↔ tán lá đẳng hướng) và “độ sắc của các nét”"],
        ["tamura", "3", f"Độ thô (coarseness), độ tương phản (contrast), tính định hướng (directionality) "
                        f"[{REF['tamura']}], lấy trung bình tại các điểm ảnh cây; cửa sổ trung bình của độ thô và "
                        "gradient có thể chứa nền trắng",
         "Ba thuộc tính kết cấu gần với cảm nhận của người"],
        ["dct", "35", f"Ảnh xám đã giải nén của toàn ảnh (gồm cả nền trắng) thu về 64×64, biến đổi cosine rời rạc "
                      f"hai chiều [{REF['dct']}], lấy khối 6×6 tần số thấp, bỏ hệ số DC",
         "Bố cục sáng – tối tổng thể của hình bóng cây trên nền trắng (phân bố theo vùng lớn)"],
    ], widths=[2.0, 1.2, 6.3, 6.5], caption="Các khối của bộ đặc trưng kết cấu / bố cục", size=9.5)
    r.p(f"Lưu ý về khối dct: đây là DCT tính lại trên toàn ảnh đã giải nén và thu nhỏ, không phải các hệ số DCT của "
        f"từng khối 8×8 mà chuẩn JPEG [{REF['jpeg']}] lưu sẵn trong tệp. Đánh chỉ số trực tiếp trên miền nén sẽ đọc "
        "các hệ số khối 8×8 đó mà không cần giải nén; cách làm của nhóm chỉ dùng chung nguyên lý (năng lượng ảnh tập "
        "trung ở vài hệ số tần số thấp) để mô tả bố cục tổng thể bằng ít chiều, và phải giải nén ảnh trước khi tính.")
    _texture_formulas(r)
    _texture_background_note(r, ctx.get("feature_analysis"))
    _l2_block_note(r, ctx.get("feature_analysis"))

    r.h(2, "3.5. Bộ đặc trưng 4 (mở rộng) – Embedding sâu MobileNetV2 (1280 chiều, độ đo cosine)")
    r.p("Các thuộc tính bậc thấp không nắm bắt hết ngữ nghĩa (“khoảng cách ngữ nghĩa”). Để bổ sung, hệ thống dùng "
        f"mạng MobileNetV2 [{REF['mobilenet']}] huấn luyện sẵn trên ImageNet [{REF['imagenet']}] (định dạng ONNX, "
        f"chạy bằng ONNX Runtime [{REF['onnx']}] trên CPU): ảnh được "
        "thu về 224×224, chuẩn hoá theo trung bình/độ lệch chuẩn ImageNet, lấy đầu ra của lớp Global Average "
        "Pooling (1280 chiều, trước lớp phân loại) và chuẩn hoá L2. Độ tương đồng cosine giữa hai embedding phản "
        "ánh sự giống nhau về hình thái tổng thể mà mạng đã học từ hàng triệu ảnh tự nhiên. Đây là đặc trưng tuỳ "
        "chọn: nếu không có model, hệ thống vẫn hoạt động với ba bộ thủ công.")
    if with_analysis and ctx.get("feature_analysis"):
        sec_info_value(r, ctx["feature_analysis"], "3.6")
        sec_example(r, ctx["feature_analysis"], "3.7")


def sec_extraction_db(r: Report, ctx: dict):
    dbs = ctx["db"]
    im = ctx["index_meta"]
    r.h(1, "4. Trích rút đặc trưng và hệ CSDL quản trị đặc trưng (Nội dung 3)")
    r.h(2, "4.1. Quy trình trích rút")
    r.p("Script scripts/extract_features.py duyệt toàn bộ ảnh trong data/manifest.csv; với mỗi ảnh: đọc và chuẩn "
        "hoá (giống hệt cách áp dụng cho ảnh truy vấn) → tách nền và lưu ảnh vào data/images_nobg → tính ba bộ đặc trưng thủ công (chạy "
        "song song nhiều tiến trình) → tính embedding theo lô 32 ảnh → ghi vào SQLite → tính thống kê chuẩn hoá cho "
        "từng bộ. Thời gian trích rút trung bình khoảng 0,1 giây/ảnh cho ba bộ thủ công (đã song song hoá) và "
        "0,02 giây/ảnh cho embedding.")
    r.h(2, "4.2. Tách nền (phân đoạn vật thể / nền)")
    seg = ctx.get("seg_stats", {})
    r.p("Mặt nạ vùng cây được tính bằng mô hình phân đoạn ngữ nghĩa SegFormer-b0 huấn luyện sẵn trên bộ ADE20K "
        "(150 lớp, trong đó có lớp “tree”; định dạng ONNX ~15 MB, chạy bằng ONNX Runtime trên CPU, ~0,13 giây/ảnh). "
        "Các điểm ảnh được gán lớp “tree” tạo thành mặt nạ thô, sau đó lọc hình thái đóng/mở, giữ thành phần liên "
        "thông có diện tích lớn và gần tâm ảnh nhất (loại các cây ở hậu cảnh) và lấp lỗ (khe trời giữa các cành) "
        "để được “hình bao” của cây. Phương án dự phòng khi không có model hoặc model không tìm thấy cây là thuật "
        "toán GrabCut khởi tạo bằng hình chữ nhật trung tâm kèm loại điểm ảnh bầu trời theo màu; ảnh vẫn không tìm "
        "được cây bị cổng kiểm soát chất lượng loại (mục 2.2)."
        + (f" Thống kê trên {sum(seg.values())} ảnh trước cổng kiểm soát: SegFormer {seg.get('segformer', 0)}, GrabCut "
           f"{seg.get('grabcut', 0)}, không tìm thấy cây {seg.get('default_rect', 0)}." if seg else ""))
    r.p("Phiên bản đầu của hệ thống dùng GrabCut làm bước chính. Khi kiểm tra chéo đặc trưng (mục 3.6), nhóm phát "
        "hiện 135/639 ảnh (21%) có vector hình dạng trùng hệt nhau: GrabCut lấy dải viền ảnh làm mẫu nền, nên khi "
        "tán cây chạm mép ảnh hoặc viền có cỏ/cây cùng màu với tán, mô hình nền “học” luôn màu của cây và trả về "
        "0% vật thể, hệ thống rơi về mặt nạ chữ nhật mặc định. GrabCut chỉ dựa vào màu nên không tách được tán lá "
        "khỏi cỏ cùng màu; mô hình ngữ nghĩa đã học khái niệm “cây” nên xử lý tốt cả cây trụi lá, ảnh đen trắng và "
        "tán chạm mép. Sau khi thay, độ chính xác P@5 của bộ hình dạng và của tổ hợp đặc trưng đều tăng.")
    r.p(SEG_CUTOUT_TEXT)
    r.p("Mặt nạ hình bao dùng cho bộ hình dạng và cổng kiểm soát chất lượng (tỉ lệ vùng cây, độ lệch tâm, mục "
        "2.2); mặt nạ điểm ảnh cây dùng cho bộ màu và bộ kết cấu.")
    r.figure(FIG / "03_segmentation.png", SEG_FIG_CAPTION, 16)
    r.h(2, "4.3. Lược đồ CSDL đặc trưng (SQLite)")
    r.p("Hệ CSDL theo mô hình lai: siêu dữ liệu quan hệ của ảnh lưu trong bảng thông thường để lọc chính xác "
        "(theo chi, giấy phép, kích thước…), còn vector đặc trưng lưu dạng BLOB float32 gắn với khoá (ảnh, bộ đặc "
        "trưng); chỉ mục được xây trên đặc trưng chứ không trên dữ liệu ảnh gốc, do đó có thể cập nhật pipeline "
        "đặc trưng mà không mất ảnh. Module src/treedb/db.py cài đặt toàn bộ thao tác.")
    r.table(["Bảng", "Cột chính", "Vai trò"], [
        ["images", "image_id (PK), filename (UNIQUE), path, width, height, format, file_size, sha1, source_title, "
                   "source_url, author, license, genus, group_label, orig_width, orig_height, fg_coverage, ingested_at",
         "Siêu dữ liệu mô tả từng ảnh (thông tin ngoài lề + nhãn)"],
        ["feature_sets", "set_name (PK), dim, description, extractor_version, metric, layout_json",
         "Danh mục bộ đặc trưng: số chiều, độ đo, bố cục các khối (để giải thích kết quả trung gian)"],
        ["features", "image_id (FK), set_name (FK), dim, vector BLOB; PK(image_id, set_name)",
         "Vector đặc trưng float32 của mỗi ảnh theo từng bộ"],
        ["feature_stats", "set_name, key (mean/std/scale), value BLOB", "Thống kê chuẩn hoá: z-score theo chiều và "
                                                                       "hệ số scale để kết hợp các bộ"],
        ["indexes", "name (PK), kind, meta_json, payload BLOB, built_at", "Chỉ mục đa chiều: PCA + toạ độ cho cây "
                                                                          "k-d; tâm cụm K-means"],
        ["image_clusters", "index_name, image_id, cluster_id", "Ảnh thuộc cụm nào (truy vấn theo phân cụm)"],
        ["query_log", "query_id, query_path, backend, weights_json, top_k, results_json, elapsed_ms, created_at",
         "Nhật ký truy vấn (phục vụ đánh giá và phản hồi)"],
    ], widths=[2.6, 8.4, 5.0], caption="Lược đồ CSDL đặc trưng", size=9.5)
    sets_rows = [[f["set_name"], str(f["dim"]), f["metric"], str(dbs["feature_sets"][f["set_name"]]["count"]),
                  ", ".join(f"{n}({d})" for n, d in f["layout"])] for f in ctx["feature_sets"]]
    r.table(["Bộ", "Chiều", "Độ đo", "Số vector", "Bố cục khối"], sets_rows, widths=[1.8, 1.4, 1.8, 2.0, 9.0],
            caption="Nội dung bảng feature_sets sau khi trích rút", size=9.5, align_center_cols={1, 2, 3})
    r.p(f"CSDL hiện có {dbs['images']} ảnh, {sum(v['count'] for v in dbs['feature_sets'].values())} vector đặc trưng "
        f"thuộc {len(dbs['feature_sets'])} bộ, dung lượng file SQLite {dbs['db_size_bytes'] / 1024 / 1024:.1f} MB.")
    r.h(2, "4.4. Chuẩn hoá và kết hợp các bộ đặc trưng")
    r.p("Các bộ có số chiều và thang đo khác nhau nên không thể cộng khoảng cách trực tiếp. Với mỗi bộ s, hệ thống "
        "lưu: mean và std theo chiều (dùng cho z-score ở các bộ dùng L2) và scale_s = khoảng cách trung bình giữa "
        "hai ảnh ngẫu nhiên trong CSDL (ước lượng trên 4 000 cặp). Khoảng cách chuẩn hoá d̃_s = d_s/scale_s có kỳ "
        "vọng ≈ 1 với cặp ảnh ngẫu nhiên, nên có thể kết hợp tuyến tính: D = Σ_s w_s·d̃_s với Σw_s = 1. Độ tương "
        "đồng hiển thị cho người dùng là sim = 1/(1 + D) ∈ (0, 1]. Trọng số mặc định: "
        + ", ".join(f"{k} = {v}" for k, v in config.DEFAULT_WEIGHTS.items()) + " (có thể đổi khi truy vấn).")
    r.h(2, "4.5. Cấu trúc chỉ mục đa chiều")
    r.p("Để tránh quét tuyến tính toàn bộ CSDL khi kích thước tăng, hệ thống xây dựng bốn cấu trúc chỉ mục trên "
        "không gian nhúng chung E (nối các vector đã chuẩn hoá của mọi bộ, nhân √w_s/scale_s để khoảng cách Euclid "
        "trong E xấp xỉ D):")
    r.bullets([
        ("Cây k-d trên không gian PCA: ", f"giảm E ({sum(f['dim'] for f in ctx['feature_sets'])} chiều) xuống "
                                           f"{im['kdtree']['pca_dim']} thành phần chính (giữ {pct(im['kdtree']['explained_variance'])} "
                                           "phương sai) rồi dựng cây k-d (SciPy cKDTree). Khi truy vấn, lấy "
                                           f"{config.CANDIDATE_POOL} láng giềng gần nhất trong cây làm tập ứng viên, "
                                           "sau đó xếp hạng lại bằng khoảng cách chính xác D (lọc – tinh chỉnh)."),
        ("Cây R (R-tree): ", f"dựng trên {im['rtree']['pca_dim']} thành phần chính đầu tiên (giữ "
                             f"{pct(im['rtree']['explained_variance'])} phương sai) bằng phương pháp nạp lô Sort-Tile-"
                             "Recursive: sắp xếp điểm theo từng trục, cắt thành các lát rồi gom thành nút; mỗi nút lưu "
                             "hình chữ nhật bao nhỏ nhất (MBR) của các con, mỗi lá ≤ 16 điểm "
                             f"({im['rtree']['n_leaves']} lá, cao {im['rtree']['height']} tầng). Tìm k láng giềng theo "
                             "kiểu “tốt nhất trước”: hàng đợi ưu tiên theo khoảng cách nhỏ nhất từ điểm truy vấn tới MBR, "
                             "chỉ mở nút có thể chứa điểm gần hơn điểm thứ k hiện có (cài đặt NumPy, src/treedb/spatial.py)."),
        ("Cây tứ phân vùng điểm (PR quadtree): ", "dựng trên 2 thành phần chính đầu tiên (giữ "
                                                  f"{pct(im['quadtree']['explained_variance'])} phương sai): ô vuông "
                                                  "chứa quá 8 điểm được chia đều thành 4 ô con NW, NE, SW, SE "
                                                  f"({im['quadtree']['n_leaves']} lá, sâu {im['quadtree']['depth']} mức); "
                                                  "tìm láng giềng cũng theo kiểu tốt nhất trước trên các ô vuông."),
        (f"Phân cụm K-means (K = {im['kmeans']['k']}): ", "cài đặt thuật toán Lloyd với khởi tạo k-means++ bằng "
                                                         "NumPy; kích thước các cụm: "
                                                         f"{im['kmeans']['sizes']}. Khi truy vấn, tính khoảng cách từ "
                                                         "vector truy vấn đến các tâm cụm, quét các ảnh trong ≥ 2 "
                                                         "cụm gần nhất (mở rộng cho tới khi đủ ứng viên) rồi xếp "
                                                         "hạng chính xác."),
    ])
    r.figure(FIG / "06_clusters.png", "Phân bố ảnh trong không gian PCA: theo cụm K-means (trái) và theo nhóm hình "
             "thái (phải)", 16)


def sec_search(r: Report, ctx: dict):
    ev = ctx["eval"]
    k = ev["k"]
    r.h(1, "5. Hệ thống tìm kiếm ảnh tương đồng (Nội dung 4)")
    r.h(2, "5.1. Sơ đồ khối, chức năng và dữ liệu vào/ra của từng khối")
    r.figure(FIG / "04_block_diagram.png", "Sơ đồ khối hệ thống: giai đoạn ngoại tuyến (trên) và trực tuyến (dưới)",
             17)
    r.table(["Khối", "Chức năng", "Dữ liệu vào", "Dữ liệu ra"], [
        ["1. Thu thập ảnh", "Duyệt category Commons, lọc theo quy tắc, tải ảnh, ghi siêu dữ liệu",
         "Danh sách category gốc", "Ảnh thô (JPEG) + raw_manifest.csv (nguồn, tác giả, giấy phép, chi)"],
        ["2. Tiền xử lý", "Xoay EXIF, RGB, resize cạnh ngắn 512, center-crop, khử trùng lặp pHash, áp dụng danh "
                          "sách kiểm duyệt, tách ảnh truy vấn thử", "Ảnh thô", "Ảnh 512×512 + manifest.csv, queries.csv"],
        ["3. Tách nền", "SegFormer (lớp tree) + lọc hình thái; dự phòng GrabCut; ghép cây lên nền trắng",
         "Ảnh RGB 512×512", "Ảnh chỉ còn cây trên nền trắng (lưu vào CSDL), mặt nạ hình bao, tỉ lệ vùng cây, độ lệch tâm"],
        ["4. Trích rút đặc trưng", "Tính 4 bộ đặc trưng", "Ảnh đã tách nền + mặt nạ",
         "4 vector: " + ", ".join(f"{f['set_name']} ({f['dim']})" for f in ctx["feature_sets"]) + " + bố cục khối"],
        ["5. CSDL SQLite", "Lưu siêu dữ liệu và vector; CRUD; thống kê", "Bản ghi ảnh + vector", "Bảng images, "
                                                                                               "feature_sets, features"],
        ["6. Chuẩn hoá & chỉ mục", "mean/std/scale từng bộ; PCA + cây k-d; K-means", "Ma trận đặc trưng",
         "feature_stats, indexes, image_clusters"],
        ["Q1. Tiền xử lý + tách nền truy vấn", "Như khối 2–3 cho ảnh mới (mọi kích thước)", "Ảnh truy vấn",
         "Ảnh 512×512 đã tách nền + mặt nạ"],
        ["Q2. Trích rút đặc trưng truy vấn", "Như khối 4", "Ảnh + mặt nạ", "Vector q của từng bộ"],
        ["Q3. Chọn ứng viên", "linear: toàn bộ; kdtree / rtree / quadtree: 60 láng giềng trên PCA; kmeans: ≥ 2 cụm "
                              "gần nhất; áp bộ lọc siêu dữ liệu nếu có",
         "q, chỉ mục", "Tập ứng viên (chỉ số ảnh)"],
        ["Q4. Tính khoảng cách", "d_s theo độ đo từng bộ; chuẩn hoá d_s/scale_s; D = Σ w_s·d̃_s",
         "q, vector ứng viên, thống kê, trọng số", "d_s, d̃_s, đóng góp w_s·d̃_s, D cho mỗi ứng viên"],
        ["Q5. Xếp hạng", "sim = 1/(1+D); sắp giảm dần; lấy top-K; ghi query_log", "D của các ứng viên",
         "5 ảnh giống nhất + độ tương đồng + bảng giá trị trung gian"],
    ], widths=[3.0, 4.6, 3.6, 4.8], caption="Chức năng và dữ liệu vào/ra của từng khối", size=9)
    r.h(3, "Quy trình thực hiện một truy vấn")
    r.numbered([
        "Người dùng cung cấp ảnh cây mới (tải lên trên giao diện web hoặc đường dẫn trên dòng lệnh) và chọn "
        "backend, số kết quả K (mặc định 5), trọng số các bộ.",
        "Ảnh được chuẩn hoá về 512×512 đúng như ảnh CSDL (nếu ảnh không vuông sẽ được cắt giữa), rồi tách nền "
        "giống hệt ảnh CSDL (cây trên nền trắng, kèm mặt nạ vùng cây).",
        "Trích rút 4 vector đặc trưng bằng chính các hàm đã dùng khi xây CSDL (đảm bảo cùng cách thức).",
        "Nạp ma trận đặc trưng và thống kê chuẩn hoá từ SQLite (một lần khi khởi động), chọn tập ứng viên theo "
        "backend.",
        "Với mỗi ứng viên tính khoảng cách từng bộ (L1/L2/cosine), chuẩn hoá theo scale, kết hợp theo trọng số "
        "thành D và độ tương đồng sim.",
        "Sắp xếp giảm dần theo sim, trả về 5 ảnh đầu cùng bảng giá trị trung gian; ghi nhật ký truy vấn.",
    ])

    # ---- 5.2 ket qua trung gian --------------------------------------------------------
    r.h(2, "5.2. Minh hoạ kết quả trung gian của quá trình truy vấn")
    ex = ctx["examples"]
    ej = ctx["example_json"]
    for i, e in enumerate(ex[:2], start=1):
        q = ej[e["stem"]]
        F = q["query"]["features"]
        r.h(3, f"Ví dụ {i}: ảnh truy vấn {e['query']} (chi thật: {e['genus'] or 'chưa rõ'}), backend {e['backend']}")
        r.p(f"Ảnh truy vấn không nằm trong CSDL. Tỉ lệ vùng cây sau phân đoạn: {pct(q['query']['mask_coverage'])}. "
            f"Một số giá trị đặc trưng đã trích rút (làm tròn 4 chữ số):")
        b = F["color"]["blocks"]
        rows = [["Màu: hsv_fg (12 ô đầu / 72)", ", ".join(f"{x:.3f}" for x in b["hsv_fg"][:12])],
                ["Màu: hsv_grid (12 ô đầu / 144)", ", ".join(f"{x:.3f}" for x in b["hsv_grid"][:12])],
                ["Màu: moments (mean H,S,V; std H,S,V; skew H,S,V)", ", ".join(f"{x:.3f}" for x in b["moments"])]]
        s = F["shape"]["blocks"]
        rows += [["Hình dạng: region (area, h/w, extent, solidity, ecc, major, minor, orient, dx, dy)",
                  ", ".join(f"{x:.3f}" for x in s["region"])],
                 ["Hình dạng: hu (7 moment, log)", ", ".join(f"{x:.2f}" for x in s["hu"])],
                 ["Hình dạng: grid 8×8 (64 bit, đọc trái→phải, trên→dưới)",
                  "".join("1" if x > 0.5 else "0" for x in s["grid"])],
                 ["Hình dạng: profile (16 dải, đỉnh→gốc)", ", ".join(f"{x:.2f}" for x in s["profile"])]]
        t = F["texture"]["blocks"]
        rows += [["Kết cấu: glcm (contrast, dissim, homog, energy, corr × d=1,3)", ", ".join(f"{x:.3f}" for x in t["glcm"])],
                 ["Kết cấu: edge (8 hướng + mật độ)", ", ".join(f"{x:.3f}" for x in t["edge"])],
                 ["Kết cấu: tamura (coarseness, contrast, directionality)", ", ".join(f"{x:.3f}" for x in t["tamura"])]]
        if "deep" in F:
            d = F["deep"]["blocks"]["mobilenetv2_gap"]
            rows.append(["Embedding: 10 chiều đầu / 1280 (chuẩn hoá L2)", ", ".join(f"{x:.4f}" for x in d[:10])])
        r.table(["Đặc trưng (khối)", "Giá trị"], rows, widths=[5.5, 10.5], caption=f"Giá trị đặc trưng của ảnh "
                f"truy vấn {e['query']}", size=9)
        r.figure(FIG / f"1{i}_{e['stem']}_features.png", f"Biểu diễn trực quan các đặc trưng của ảnh truy vấn {e['query']}", 17)
        sets = q["sets"]
        hdr = ["Hạng", "Ảnh", "Chi"] + [f"d̃ {s_}" for s_ in sets] + ["D", "sim"]
        body = []
        for res in q["results"]:
            body.append([str(res["rank"]), res["filename"], res["genus"] or "—"]
                        + [f"{res['per_set'][s_]['norm']:.3f}" for s_ in sets]
                        + [f"{res['distance']:.3f}", f"{res['similarity']:.3f}"])
        r.table(hdr, body, caption=f"Khoảng cách chuẩn hoá từng bộ, khoảng cách kết hợp và độ tương đồng của top-{k} "
                f"(trọng số: " + ", ".join(f"{s_}={q['weights'][s_]:.2f}" for s_ in sets) + ")", size=9.5,
                align_center_cols=set(range(3, 3 + len(sets) + 2)))
        r.p("Khoảng cách thô (raw) tương ứng của hạng 1: " + ", ".join(
            f"{s_} = {q['results'][0]['per_set'][s_]['raw']:.4f}" for s_ in sets) + "; sau khi chia cho scale "
            "từng bộ và nhân trọng số, tổng D = " + f3(q["results"][0]["distance"]) + " → sim = 1/(1+D) = "
            + f3(q["results"][0]["similarity"]) + ".")
        r.figure(FIG / f"1{i}_{e['stem']}_result.png", f"Kết quả top-{k} cho ảnh {e['query']} và đóng góp của từng "
                 "bộ đặc trưng vào khoảng cách kết hợp", 17)
        tm = q["timing_ms"]
        r.p("Thời gian xử lý (ms): " + ", ".join(f"{kk} = {v:.1f}" for kk, v in tm.items()) + ".")
    for i, e in enumerate(ex[2:4], start=3):
        q = ej[e["stem"]]
        r.h(3, f"Ví dụ {i}: ảnh {e['query']} (chi thật: {e['genus'] or 'chưa rõ'}) với backend {e['backend']}")
        info = q["index_info"]
        if e["backend"] == "kdtree":
            r.p(f"Cây k-d trên {info['pca_dim']} thành phần PCA trả về {q['n_candidates']} ứng viên trong "
                f"{q['timing_ms']['candidates']:.2f} ms (khoảng cách trong không gian PCA của 5 ứng viên đầu: "
                + ", ".join(f"{x:.3f}" for x in info["tree_dist"][:5]) + "); các ứng viên được xếp hạng lại bằng D.")
        else:
            cd = info["centroid_dist"]
            r.p(f"Khoảng cách từ vector truy vấn đến {len(cd)} tâm cụm: " + ", ".join(
                f"cụm {c} = {v:.3f}" for c, v in sorted(cd.items(), key=lambda kv: kv[1])) + f". Hệ thống quét các "
                f"cụm {info['clusters_used']} ({q['n_candidates']} ảnh / {q['n_database']}) rồi xếp hạng chính xác.")
        r.code(ctx["example_txt"][e["stem"]], size=8)
        r.figure(FIG / f"1{i}_{e['stem']}_result.png", f"Kết quả top-{k} cho ảnh {e['query']} (backend {e['backend']})",
                 17)

    # ---- 5.3 danh gia ------------------------------------------------------------------
    sec_filter_feedback(r, ctx)
    r.h(2, "5.4. Đánh giá kết quả")
    r.h(3, "Phương pháp")
    r.p(f"Vì bộ dữ liệu có nhãn chi (genus) suy ra từ category nguồn, hệ thống đánh giá theo cách leave-one-out: "
        f"lần lượt lấy từng ảnh có nhãn thuộc các chi có ≥ 5 ảnh làm truy vấn ({ev['n_queries']} truy vấn, các chi: "
        + ", ".join(f"{g} ({c})" for g, c in ev["genera"].items()) + f"), tìm top-{k} trong {ev['n_database'] - 1} "
        f"ảnh còn lại và tính: P@{k} (tỉ lệ ảnh trong top-{k} cùng chi), P@1, mAP@{k}, và P@{k} theo nhóm hình thái "
        f"(lá rộng/lá kim). Đường cơ sở ngẫu nhiên: P@{k} = {f3(ev['random_baseline']['p_at_k'])} theo chi và "
        f"{f3(ev['random_baseline']['group_p_at_k'])} theo nhóm. Lưu ý nhãn chi là tiêu chí khắt khe: hai cây cùng "
        "chi chụp ở mùa khác nhau có thể trông rất khác, và hai cây khác chi có thể có dáng rất giống nhau; con số "
        "tuyệt đối vì vậy thấp hơn cảm nhận trực quan về “ảnh giống nhau”.")
    fs = ev["feature_sets"]
    rows = [[name, f3(v["p_at_k"]), f3(v["p_at_1"]), f3(v["ap_at_k"]), f3(v["group_p_at_k"]),
             f"{v['ms_per_query']:.1f}"] for name, v in fs.items()]
    rows.append(["(ngẫu nhiên)", f3(ev["random_baseline"]["p_at_k"]), "—", "—",
                 f3(ev["random_baseline"]["group_p_at_k"]), "—"])
    r.table(["Cấu hình đặc trưng", f"P@{k} chi", "P@1 chi", f"mAP@{k}", f"P@{k} nhóm", "ms/truy vấn"], rows,
            widths=[5.2, 2.0, 2.0, 2.0, 2.2, 2.4], caption="Độ chính xác truy vấn theo từng bộ đặc trưng và các "
            "cách kết hợp (backend linear)", size=9.5, align_center_cols={1, 2, 3, 4, 5})
    be = ev["backends"]
    rows = [[b, f3(v["recall_vs_linear"]), f3(v["p_at_k"]), f3(v["ap_at_k"]), f"{v['ms_per_query']:.2f}"]
            for b, v in be.items()]
    r.table(["Backend", f"Recall@{k} so với linear", f"P@{k} chi", f"mAP@{k}", "ms/truy vấn (xếp hạng)"], rows,
            widths=[3, 4, 3, 3, 3.5], caption="So sánh các chiến lược chọn ứng viên (cấu hình trọng số mặc định, "
            f"{be['linear']['n_queries']} truy vấn)", size=9.5, align_center_cols={1, 2, 3, 4})
    r.figure(FIG / "07_evaluation.png", "Độ chính xác theo bộ đặc trưng (trái) và so sánh backend (phải)", 17)
    best = max(fs.items(), key=lambda kv: kv[1]["p_at_k"])
    im_rt = ctx["index_meta"].get("rtree", {}).get("pca_dim", "—")
    hc = fs.get("handcrafted(color+shape+texture)", {})
    comb = fs.get("combined(default)", {})
    r.h(3, "Nhận xét")
    r.bullets([
        f"Mọi bộ đặc trưng đều vượt xa đường cơ sở ngẫu nhiên (P@{k} theo chi {f3(ev['random_baseline']['p_at_k'])}): "
        f"màu sắc đạt {f3(fs['color']['p_at_k'])}, kết cấu {f3(fs['texture']['p_at_k'])}, hình dạng "
        f"{f3(fs['shape']['p_at_k'])}" + (f", embedding {f3(fs['deep']['p_at_k'])}" if "deep" in fs else "") + ".",
        f"Trong các đặc trưng thủ công, màu sắc mạnh nhất vì mùa/loại lá/bối cảnh gắn chặt với chi trong bộ dữ "
        f"liệu (ví dụ thông luôn xanh sẫm, bạch dương thân trắng); hình dạng yếu nhất khi dùng riêng vì "
        f"cùng một chi có nhiều dáng (tuổi cây, cắt tỉa, gió) và hình bao chỉ là hình chiếu 2D, nhưng bổ sung tốt khi kết hợp: ba bộ thủ công gộp lại "
        f"đạt P@{k} = {f3(hc.get('p_at_k', 0))} (mAP {f3(hc.get('ap_at_k', 0))}), cao hơn từng bộ riêng lẻ.",
        f"Kết hợp cả bốn bộ với trọng số mặc định đạt P@{k} = {f3(comb.get('p_at_k', 0))}, P@1 = "
        f"{f3(comb.get('p_at_1', 0))}, mAP@{k} = {f3(comb.get('ap_at_k', 0))}; theo nhóm lá rộng/lá kim đạt "
        f"{f3(comb.get('group_p_at_k', 0))} so với ngẫu nhiên {f3(ev['random_baseline']['group_p_at_k'])}. Cấu hình "
        f"tốt nhất trong thử nghiệm là “{best[0]}” với P@{k} = {f3(best[1]['p_at_k'])}.",
        f"Cây R giữ {pct(be.get('rtree', {}).get('recall_vs_linear', 0))} và cây tứ phân giữ "
        f"{pct(be.get('quadtree', {}).get('recall_vs_linear', 0))} kết quả top-{k} của quét tuyến tính: cả hai tìm "
        "đúng láng giềng gần nhất trong không gian của chúng, nhưng không gian đó chỉ có "
        f"{im_rt} và 2 chiều PCA nên bỏ sót nhiều thông tin; đây là lý do cây R/tứ phân hợp với dữ liệu ít chiều "
        "(toạ độ, vùng ảnh) hơn là vector đặc trưng hàng trăm chiều.",
        f"Cây k-d trên PCA giữ được {pct(be.get('kdtree', {}).get('recall_vs_linear', 0))} kết quả top-{k} của quét "
        f"tuyến tính với thời gian xếp hạng giảm khoảng "
        f"{be['linear']['ms_per_query'] / max(be.get('kdtree', {}).get('ms_per_query', 1), 1e-6):.0f} lần; "
        f"K-means giữ {pct(be.get('kmeans', {}).get('recall_vs_linear', 0))} khi chỉ quét ≥ 2 cụm. Với "
        f"{ev['n_database']} ảnh, quét tuyến tính vẫn chỉ mất ~{be['linear']['ms_per_query']:.0f} ms nên được dùng "
        "mặc định; chỉ mục phát huy tác dụng khi CSDL lớn hơn nhiều.",
        "Thời gian trả lời một truy vấn hoàn chỉnh (kể cả tách nền và trích rút) khoảng 0,7–1,2 giây trên CPU, "
        "trong đó tách nền bằng SegFormer và trích rút đặc trưng chiếm phần lớn.",
        "Hạn chế: nhãn chi tự động từ category có thể sai/thiếu; phân đoạn đôi khi gộp hàng cây hậu cảnh dính liền tán vào vùng cây; các "
        "đặc trưng thủ công nhạy với ánh sáng và mùa; embedding ImageNet không được huấn luyện riêng cho cây. "
        "Hướng cải thiện: tinh chỉnh mạng trên dữ liệu cây, học trọng số kết hợp từ lịch sử phản hồi của người "
        "dùng, phân đoạn từng cây (instance segmentation) để tách cây chính khỏi hàng cây phía sau.",
    ])


def sec_filter_feedback(r: Report, ctx: dict, num: str = "5.3"):
    ev = ctx["eval"]
    fb = ev.get("feedback", {})
    k = ev["k"]
    r.h(2, f"{num}. Lọc theo siêu dữ liệu và phản hồi liên quan")
    r.p("Lọc theo siêu dữ liệu (kết hợp truy vấn quan hệ với truy vấn theo nội dung): người dùng có thể giới hạn "
        "kết quả theo chi, nhóm hình thái hoặc giấy phép – các thuộc tính lưu trong bảng images. Với quét tuyến "
        "tính, bộ lọc được áp lên toàn bộ CSDL trước khi tính khoảng cách; với các chỉ mục, tập ứng viên được nới "
        f"rộng gấp đôi cho tới khi có đủ {k} ảnh thoả điều kiện.")
    r.p("Phản hồi liên quan: sau lượt truy vấn đầu, người dùng đánh dấu một số ảnh kết quả là liên quan (R) hoặc "
        "không liên quan (N); vector truy vấn của từng bộ đặc trưng được dịch chuyển theo công thức Rocchio "
        "q' = (α·q + β·tb(R) − γ·tb(N)) / (α + β − γ) với α = 1, β = 0,75, γ = 0,25 rồi truy vấn lại; phép chia cho "
        "tổng hệ số giữ q' cùng thang đo với các vector trong CSDL. Các khối biểu đồ màu được cắt "
        "giá trị âm về 0 và chuẩn hoá lại để vẫn là phân bố hợp lệ (src/treedb/feedback.py).")
    if fb:
        r.p(f"Mô phỏng trên {fb['n_queries']} truy vấn có nhãn (ảnh cùng chi trong top-{k} được coi là liên quan, "
            f"khác chi là không liên quan, một vòng phản hồi): P@{k} tăng từ {f3(fb['p_at_k_before'])} lên "
            f"{f3(fb['p_at_k_after'])}. Lưu ý các ảnh đã được đánh dấu liên quan có thể xuất hiện lại trong kết quả "
            "mới, nên con số này phản ánh cả việc giữ lại ảnh đúng lẫn tìm thêm ảnh đúng.")


def sec_demo(r: Report, ctx: dict):
    r.h(1, "6. Demo hệ thống (Nội dung 5)")
    r.p("Hệ thống có hai cách sử dụng: giao diện web Streamlit và dòng lệnh.")
    r.h(2, "6.1. Giao diện web")
    r.code("streamlit run app/streamlit_app.py")
    r.p("Thanh bên hiển thị thống kê CSDL (số ảnh, các bộ đặc trưng), cho phép chọn backend (linear / kdtree / "
        "rtree / quadtree / kmeans), số kết quả K, trọng số từng bộ đặc trưng và bộ lọc siêu dữ liệu (chi, nhóm, "
        "giấy phép). Dưới mỗi ảnh kết quả có ô đánh giá R (liên quan) / N (không liên quan) để truy vấn lại với phản hồi liên quan. Người dùng tải lên một ảnh cây bất kỳ (JPG/PNG) hoặc "
        "chọn một ảnh có sẵn; hệ thống hiển thị ảnh đã chuẩn hoá cùng ảnh sau tách nền, bảng thời gian xử lý, 5 ảnh "
        "giống nhất kèm độ tương đồng, bảng khoảng cách chuẩn hoá và đóng góp của từng bộ, biểu đồ các giá trị đặc "
        "trưng trung gian (biểu đồ HSV, lưới hình dạng, profile, LBP, GLCM, DCT) và, với backend chỉ mục, thông "
        "tin ứng viên/cụm được quét.")
    shot = FIG / "08_demo_streamlit.png"
    if shot.exists():
        r.figure(shot, "Giao diện demo Streamlit", 17)
    r.h(2, "6.2. Dòng lệnh")
    r.code("python scripts/query.py --image data/queries/query_01.jpg --backend linear --top-k 5 \\\n"
           "       --weights color=0.3,shape=0.25,texture=0.2,deep=0.25 --json out.json --fig out.png")
    r.p("Lệnh in bảng kết quả (như các khối văn bản ở mục 5.2), ghi toàn bộ giá trị trung gian ra JSON và vẽ hình "
        "kết quả.")


def sec_conclusion(r: Report, ctx: dict):
    ev = ctx["eval"]
    comb = ev["feature_sets"].get("combined(default)", {})
    r.h(1, "7. Kết luận và hướng phát triển")
    r.p(f"Bài tập đã hoàn thành đầy đủ năm yêu cầu: (1) sưu tầm và chuẩn hoá bộ dữ liệu {ctx['db']['images']} ảnh cây "
        f"thân gỗ đơn lẻ, cùng kích thước, có siêu dữ liệu nguồn/giấy phép và nhãn chi, kèm mô tả điểm giống/khác; "
        f"(2) thiết kế bốn bộ đặc trưng (màu sắc, hình dạng, kết cấu/bố cục, embedding sâu) với phân tích giá trị "
        f"thông tin của từng khối; (3) cài đặt các thuật toán trích rút và hệ CSDL SQLite quản trị đặc trưng theo mô "
        f"hình lai cùng chỉ mục k-d tree và K-means; (4) xây dựng hệ thống tìm kiếm trả về 5 ảnh giống nhất với đầy "
        f"đủ giá trị trung gian, đạt P@5 = {f3(comb.get('p_at_k', 0))} theo chi (gấp "
        f"{comb.get('p_at_k', 0) / max(ev['random_baseline']['p_at_k'], 1e-9):.1f} lần ngẫu nhiên); (5) demo bằng "
        f"giao diện web và dòng lệnh.")
    r.p("Hướng phát triển: mở rộng bộ dữ liệu với nhãn loài do chuyên gia gán; học trọng số kết hợp các bộ đặc "
        "trưng từ phản hồi của người dùng; phân đoạn theo từng thể hiện cây (instance segmentation); "
        "tinh chỉnh mạng nơ-ron trên ảnh cây; triển khai CSDL vector (FAISS/pgvector) khi số ảnh lên hàng triệu.")


def appendix(r: Report, ctx: dict):
    r.h(1, "Phụ lục A. Cấu trúc mã nguồn và hướng dẫn chạy")
    r.code("""CSDL-DPT/
  data/images_nobg/         ảnh CSDL 512x512 đã tách nền data/manifest.csv
  data/images/              ảnh chuẩn hoá (còn nền), đầu vào bước tách nền
  data/queries/             ảnh truy vấn thử            data/queries.csv, data/manual_exclude.csv
  db/tree_features.sqlite   CSDL đặc trưng
  src/treedb/config.py      cấu hình chung
  src/treedb/collect.py     sưu tầm ảnh (Wikimedia Commons API)
  src/treedb/preprocess.py  chuẩn hoá, khử trùng lặp, kiểm duyệt, tách ảnh truy vấn
  src/treedb/segment.py     tách nền: phân đoạn vật thể / nền (SegFormer, dự phòng GrabCut)
  src/treedb/segformer.py   mô hình phân đoạn ngữ nghĩa SegFormer-b0 ADE20K (ONNX)
  src/treedb/analysis.py    phân tích giá trị thông tin của đặc trưng (Fisher, 1-NN)
  src/treedb/features/      color.py, shape.py, texture.py, deep.py, __init__.py (extract_all)
  src/treedb/db.py          lược đồ và thao tác SQLite
  src/treedb/index.py       chuẩn hoá, khoảng cách, PCA, cây k-d, K-means
  src/treedb/search.py      pipeline truy vấn (Searcher), giải thích kết quả
  src/treedb/evaluate.py    đánh giá leave-one-out
  src/treedb/visualize.py   hình minh hoạ
  scripts/                  build_dataset, extract_features, build_index, run_evaluation, make_figures,
                            query, build_docs
  app/streamlit_app.py      demo web
  results/                  evaluation.json, index_meta.json, query_examples/, excluded_images.csv
  docs/                     báo cáo (docx, pdf) và figures/""", size=8.5)
    r.code("""pip install -r requirements.txt
python scripts/build_dataset.py       # 1. sưu tầm + chuẩn hoá
python scripts/extract_features.py    # 2-3. tách nền, trích rút, ghi CSDL
python scripts/build_index.py         # 3b. chỉ mục kd-tree + K-means
python scripts/run_evaluation.py      # 4c. đánh giá
python scripts/make_figures.py        # hình + ví dụ truy vấn
python scripts/build_docs.py          # sinh báo cáo
python scripts/query.py --image <anh.jpg>
streamlit run app/streamlit_app.py""", size=8.5)
    r.h(1, "Phụ lục B. Trích danh sách nguồn ảnh")
    r.p("Toàn bộ ảnh lấy từ Wikimedia Commons theo giấy phép mở; danh sách đầy đủ (tiêu đề, URL trang mô tả, tác "
        "giả, giấy phép) nằm trong data/manifest.csv. Dưới đây là 25 dòng đầu:")
    rows = [[x["filename"], x["source_title"].replace("File:", "")[:55], (x["author"] or "")[:22],
             x["license"], x["genus"] or "—"] for x in ctx["manifest"][:25]]
    r.table(["File", "Tiêu đề nguồn", "Tác giả", "Giấy phép", "Chi"], rows, widths=[2.4, 6.6, 3.2, 2.2, 1.8],
            caption="Trích danh sách nguồn ảnh", size=8.5)
    rows = [[x["filename"], x["source_title"].replace("File:", "")[:60], x["genus"] or "—", x["group"]]
            for x in ctx["queries"]]
    r.table(["File", "Tiêu đề nguồn", "Chi", "Nhóm"], rows, widths=[2.4, 8.6, 2.5, 2.5],
            caption="Các ảnh truy vấn thử (không nằm trong CSDL)", size=8.5)


# ---------------------------------------------------------------------------------------
def build(ctx: dict) -> Path:
    r = Report()
    cover(r, ctx)
    toc(r)
    sec_intro(r, ctx)
    sec_dataset(r, ctx)
    sec_features(r, ctx)
    sec_extraction_db(r, ctx)
    sec_search(r, ctx)
    sec_demo(r, ctx)
    sec_conclusion(r, ctx)
    appendix(r, ctx)
    return r.save(OUT_DOCX)


WORD_PDF_PS = """$ErrorActionPreference = 'Stop'
$w = New-Object -ComObject Word.Application
$w.Visible = $false
$w.DisplayAlerts = 0
try {
    $d = $w.Documents.Open($env:DOCX_IN, $false, $true)
    $d.ExportAsFixedFormat($env:PDF_OUT, 17)
    $d.Close(0)
} finally { $w.Quit() }"""


def to_pdf(docx: Path) -> Path | None:
    """docx -> pdf bang LibreOffice; neu khong co thi dung Microsoft Word (Windows, qua PowerShell COM)."""
    pdf = docx.with_suffix(".pdf")
    if SOFFICE.exists():
        subprocess.run([str(SOFFICE), "--headless", "--convert-to", "pdf", "--outdir", str(docx.parent), str(docx)],
                       check=True, capture_output=True, timeout=300)
    elif sys.platform == "win32" and shutil.which("powershell"):
        env = {**os.environ, "DOCX_IN": str(docx.resolve()), "PDF_OUT": str(pdf.resolve())}
        proc = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", WORD_PDF_PS],
                              env=env, capture_output=True, text=True, timeout=300)
        if proc.returncode != 0:
            print(f"[pdf] Word khong chuyen duoc PDF: {(proc.stderr or proc.stdout).strip()[-300:]}")
            return None
    else:
        print("[pdf] khong tim thay LibreOffice hay Microsoft Word; bo qua chuyen PDF")
        return None
    return pdf if pdf.exists() else None


if __name__ == "__main__":
    ctx = load_context()
    out = build(ctx)
    print(f"[docx] {out} ({out.stat().st_size / 1024:.0f} KB)")
    pdf = to_pdf(out)
    if pdf:
        print(f"[pdf] {pdf} ({pdf.stat().st_size / 1024:.0f} KB)")
