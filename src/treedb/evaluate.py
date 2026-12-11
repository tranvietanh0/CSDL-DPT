"""Đánh giá chất lượng tìm kiếm trên ảnh có nhãn chi bằng cách bỏ-một và truy vấn với ảnh giữ riêng.

P@K là tỷ lệ ảnh cùng chi trong K kết quả đầu. P@1 chỉ xét hạng đầu.
AP@K lấy trung bình precision tại các hạng có ảnh liên quan trong top-K, còn mAP lấy trung bình qua các truy vấn.
Đo thêm P@K theo nhóm hình thái và P@K khi loại ứng viên cùng tác giả.

So sánh các bộ đặc trưng, trọng số, phương án tìm kiếm và một vòng phản hồi Rocchio.
Chạy python scripts/run_evaluation.py để ghi results/evaluation.json.
"""
from __future__ import annotations

import csv
import json
import time
from collections import Counter

import numpy as np

from . import config, db
from .search import Searcher

# Chọn làm truy vấn các ảnh thuộc chi có ít nhất 5 ảnh.
MIN_PER_GENUS = 5


# Lấy chi cây và nhóm hình thái cho từng ảnh. Chi có thể chưa được xác định.
def _labels(conn):
    imgs = db.list_images(conn)
    genus = {int(r["image_id"]): (r.get("genus") or "") for r in imgs}
    group = {int(r["image_id"]): (r.get("group_label") or "unknown") for r in imgs}
    return genus, group


def _authors(conn) -> dict[int, str]:
    return {int(r["image_id"]): (r.get("author") or "").strip() for r in db.list_images(conn)}


def same_author_ids(author: str, authors: dict[int, str]) -> set[int]:
    """Trả về mã ảnh có cùng tên tác giả đã biết. Với tác giả trống, không loại ảnh nào."""
    return {i for i, a in authors.items() if a and a == author.strip()} if author.strip() else set()


# Ảnh được tính là liên quan khi có cùng nhãn chi với ảnh truy vấn.
# Tính tỷ lệ ảnh liên quan trong các kết quả đầu được trả về.
# Lấy trung bình precision tại các hạng có kết quả liên quan.
def _metrics(rows: list[dict], q_genus: str, q_group: str, k: int) -> dict:
    rel = [r["genus"] == q_genus for r in rows[:k]]
    grp = [r["group"] == q_group for r in rows[:k]]
    hits, ap = 0, 0.0
    for i, r in enumerate(rel, start=1):
        if r:
            hits += 1
            ap += hits / i
    return {"p_at_k": float(np.mean(rel)) if rel else 0.0, "p_at_1": float(rel[0]) if rel else 0.0,
            "ap_at_k": ap / min(k, max(hits, 1)) if hits else 0.0,
            "group_p_at_k": float(np.mean(grp)) if grp else 0.0}


def evaluate_config(searcher: Searcher, queries: list[int], genus: dict, group: dict, weights: dict,
                    backend: str = "linear", k: int = config.TOP_K, authors: dict[int, str] | None = None) -> dict:
    searcher.space.set_weights(weights)
    # Lần lượt truy vấn từng ảnh có nhãn, bỏ chính ảnh đó và cộng dồn chỉ số.
    agg = Counter()
    t0 = time.perf_counter()
    per_query = {}
    for qid in queries:
        res = searcher.query_by_id(qid, top_k=k, backend=backend)
        m = _metrics(res["results"], genus[qid], group[qid], k)
        per_query[qid] = [r["image_id"] for r in res["results"]]
        for key, v in m.items():
            agg[key] += v
    n = max(len(queries), 1)
    out = {key: agg[key] / n for key in ("p_at_k", "p_at_1", "ap_at_k", "group_p_at_k")}
    out["ms_per_query"] = (time.perf_counter() - t0) * 1000 / n
    if authors is not None:   # Lượt tính khác tác giả được thực hiện riêng và không tính vào thời gian trên.
        other = []
        for qid in queries:
            res = searcher.query_by_id(qid, top_k=k, backend=backend,
                                       exclude_ids=same_author_ids(authors[qid], authors))
            other.append(_metrics(res["results"], genus[qid], group[qid], k)["p_at_k"])
        out["p_at_k_other_author"] = float(np.mean(other)) if other else 0.0
    out["n_queries"] = len(queries)
    out["weights"] = dict(searcher.space.weights)
    out["backend"] = backend
    out["_top"] = per_query
    return out


def evaluate_feedback(searcher, queries: list[int], genus: dict, k: int = config.TOP_K) -> dict:
    """Mô phỏng một lượt phản hồi, đánh dấu ảnh cùng chi là liên quan và áp dụng Rocchio.

    Đo P@K trước và sau trên toàn bộ top-K. Phép đo có thể tính lại các ảnh đã đánh dấu.
    Ở tập còn lại, dùng hạng K+1 đến 2K trước phản hồi và loại mọi ảnh đã thấy khỏi kết quả mới.
    """
    searcher.space.set_weights(config.DEFAULT_WEIGHTS)
    before, after, before_res, after_res = [], [], [], []
    for q in queries:
        g = genus.get(q)
        if not g:
            continue
        first = searcher.query_by_id(q, top_k=2 * k)
        shown, nxt = first["results"][:k], first["results"][k:2 * k]
        first = {**first, "results": shown}
        rel = [r["image_id"] for r in shown if genus.get(r["image_id"]) == g]
        non = [r["image_id"] for r in shown if genus.get(r["image_id"]) != g]
        second = searcher.refine(first, rel, non, top_k=k, exclude_ids={q})
        resid = searcher.refine(first, rel, non, top_k=k, exclude_ids={q} | set(rel) | set(non))
        before.append(len(rel) / k)
        after.append(sum(genus.get(r["image_id"]) == g for r in second["results"]) / k)
        before_res.append(sum(genus.get(r["image_id"]) == g for r in nxt) / k)
        after_res.append(sum(genus.get(r["image_id"]) == g for r in resid["results"]) / k)
    return {"n_queries": len(before), "p_at_k_before": float(np.mean(before)), "p_at_k_after": float(np.mean(after)),
            "p_at_k_before_residual": float(np.mean(before_res)), "p_at_k_after_residual": float(np.mean(after_res)),
            "alpha_beta_gamma": [1.0, 0.75, 0.25]}


def index_recall_breakdown(searcher: Searcher, queries: list[int], k: int = config.TOP_K,
                           pool: int = config.CANDIDATE_POOL, big_pool: int = 150) -> dict:
    """Đo nguyên nhân mất độ phủ so với quét tuyến tính.

    Kiểm tra cây k-d và cây R bằng quét toàn bộ trong cùng không gian PCA.
    So sánh tỷ lệ top-K của D xuất hiện trong tập ứng viên trên PCA và trên không gian nhúng đầy đủ.
    Tính thêm độ phủ khi tăng số ứng viên từ pool lên big_pool.
    """
    searcher.space.set_weights(config.DEFAULT_WEIGHTS)
    E = searcher.space.embed_matrix()
    kd, rt = searcher.kd, searcher.spatial("rtree_pca")
    exact_kd = exact_rt = 0
    r_pca = r_full = r_big = 0.0
    for q in queries:
        p = searcher.space.pos[q]
        lin = {r["image_id"] for r in searcher.query_by_id(q, top_k=k)["results"]}
        feats = {s: searcher.space.X[s][p] for s in searcher.space.sets}
        for idx, Z in ((kd, kd.Z), (rt, rt.Z)):
            c = idx.candidates(searcher.space, feats, pool)
            brute = np.argsort(((Z - c["z"]) ** 2).sum(1), kind="stable")[:pool]
            ok = set(np.asarray(c["rows"]).tolist()) == set(brute.tolist())
            if idx is kd:
                exact_kd += ok
            else:
                exact_rt += ok

        def cand(M, n):
            return {int(searcher.space.ids[i]) for i in np.argsort(((M - M[p]) ** 2).sum(1), kind="stable")[:n + 1]}
        r_pca += len(lin & cand(kd.Z, pool)) / k
        r_full += len(lin & cand(E, pool)) / k
        r_big += len(lin & cand(kd.Z, big_pool)) / k
    n = max(len(queries), 1)
    return {"n_queries": len(queries), "pool": pool, "big_pool": big_pool, "pca_dim": int(kd.Z.shape[1]),
            "kdtree_exact": exact_kd / n, "rtree_exact": exact_rt / n,
            "recall_pca": r_pca / n, "recall_full_embedding": r_full / n, "recall_pca_big_pool": r_big / n}


def evaluate_holdout(searcher: Searcher, genus_counts: Counter, authors: dict[int, str], k: int = config.TOP_K) -> dict:
    """Đo P@K trên ảnh giữ riêng bằng toàn bộ luồng truy vấn, quét tuyến tính và trọng số mặc định.
    Ảnh kết quả chưa có nhãn được tính là sai để lấy ước lượng cận dưới.
    """
    if not config.QUERY_MANIFEST.exists():
        return {}
    searcher.space.set_weights(config.DEFAULT_WEIGHTS)
    rows = []
    for r in csv.DictReader(open(config.QUERY_MANIFEST, encoding="utf-8")):
        res = searcher.query(config.QUERY_DIR / r["filename"], top_k=k, log=False)
        feats = {s: f["vector"] for s, f in res["query"]["features"].items()}
        excl = same_author_ids(r.get("author", ""), authors)
        other = searcher._rank(feats, k, "linear", excl or None, {})["results"] if excl else res["results"]
        rows.append({"filename": r["filename"], "genus": r["genus"], "n_genus_in_db": int(genus_counts.get(r["genus"], 0)),
                     "n_same_author_in_db": len(excl),
                     "p_at_k": float(np.mean([x["genus"] == r["genus"] for x in res["results"]])),
                     "p_at_k_other_author": float(np.mean([x["genus"] == r["genus"] for x in other])),
                     "n_unlabeled": sum(1 for x in res["results"] if not x["genus"]),
                     "top_genera": [x["genus"] for x in res["results"]]})
    present = [x for x in rows if x["n_genus_in_db"] > 0]
    mean = lambda xs, key: float(np.mean([x[key] for x in xs])) if xs else 0.0  # noqa: E731
    return {"n_queries": len(rows), "n_genus_present": len(present), "queries": rows,
            "p_at_k": mean(rows, "p_at_k"), "p_at_k_present": mean(present, "p_at_k"),
            "p_at_k_other_author_present": mean(present, "p_at_k_other_author")}


# Chạy các phép đánh giá và ghi results/evaluation.json.
def run(k: int = config.TOP_K, n_backend_queries: int = 150, seed: int = 0) -> dict:
    conn = db.connect()
    searcher = Searcher(conn)
    genus, group = _labels(conn)
    authors = _authors(conn)
    counts = Counter(g for g in genus.values() if g)
    eligible = sorted(g for g, c in counts.items() if c >= MIN_PER_GENUS)
    queries = sorted(i for i, g in genus.items() if g in eligible and i in searcher.space.pos)
    n_db = len(searcher.space.ids)
    # Đường cơ sở ngẫu nhiên là xác suất một ảnh chọn ngẫu nhiên có cùng chi.
    rand_p = float(np.mean([(counts[genus[q]] - 1) / (n_db - 1) for q in queries])) if queries else 0.0
    grp_counts = Counter(group[i] for i in searcher.space.ids.tolist())
    rand_grp = float(np.mean([(grp_counts[group[q]] - 1) / (n_db - 1) for q in queries])) if queries else 0.0
    rand_other = []   # Tính lại đường cơ sở sau khi loại các ảnh cùng tác giả.
    for q in queries:
        same = same_author_ids(authors[q], authors) | {q}
        pool = n_db - len(same)
        hit = counts[genus[q]] - sum(1 for i in same if genus.get(i) == genus[q])
        rand_other.append(hit / max(pool, 1))
    n_same = sum(1 for q in queries if same_author_ids(authors[q], authors) - {q})

    sets = searcher.space.sets
    # So sánh từng bộ, các tổ hợp và hai cấu hình trọng số mặc định hoặc bằng nhau.
    configs = {s: {s: 1.0} for s in sets}
    configs["handcrafted(color+shape+texture)"] = {"color": 0.4, "shape": 0.3, "texture": 0.3}
    configs["combined(default)"] = dict(config.DEFAULT_WEIGHTS)
    configs["combined(equal)"] = {s: 1.0 for s in sets}
    configs["color+shape"] = {"color": 0.5, "shape": 0.5}
    if "deep" in sets:
        configs["deep+shape"] = {"deep": 0.6, "shape": 0.4}
        configs["deep+color+shape"] = {"deep": 0.5, "color": 0.25, "shape": 0.25}

    report: dict = {"n_database": n_db, "n_queries": len(queries), "k": k, "genera": {g: counts[g] for g in eligible},
                    "n_queries_with_same_author": n_same,
                    "random_baseline": {"p_at_k": rand_p, "group_p_at_k": rand_grp,
                                        "p_at_k_other_author": float(np.mean(rand_other)) if rand_other else 0.0},
                    "feature_sets": {}}
    for name, w in configs.items():
        r = evaluate_config(searcher, queries, genus, group, w, "linear", k, authors=authors)
        r.pop("_top")
        report["feature_sets"][name] = r
        print(f"[eval] {name:<32} P@{k}={r['p_at_k']:.3f} (khac tac gia {r['p_at_k_other_author']:.3f}) "
              f"P@1={r['p_at_1']:.3f} mAP@{k}={r['ap_at_k']:.3f} nhom-P@{k}={r['group_p_at_k']:.3f}  "
              f"({r['ms_per_query']:.1f} ms/truy van)", flush=True)

    # Giữ trọng số mặc định khi so sánh phương án tìm kiếm.
    # So sánh năm cách chọn ứng viên trên mẫu 150 truy vấn với hạt giống cố định.
    rng = np.random.default_rng(seed)
    sub = sorted(rng.choice(queries, size=min(n_backend_queries, len(queries)), replace=False).tolist())
    base = evaluate_config(searcher, sub, genus, group, config.DEFAULT_WEIGHTS, "linear", k)
    report["backends"] = {"linear": {kk: v for kk, v in base.items() if kk != "_top"}}
    report["backends"]["linear"]["recall_vs_linear"] = 1.0
    for be in ("kdtree", "rtree", "quadtree", "kmeans"):
        try:
            r = evaluate_config(searcher, sub, genus, group, config.DEFAULT_WEIGHTS, be, k)
        except RuntimeError as e:
            print(f"[eval] {be}: {e}")
            continue
        # Độ phủ so với quét tuyến tính là tỷ lệ giao nhau giữa hai tập top-K.
        overlap = [len(set(r["_top"][q]) & set(base["_top"][q])) / k for q in sub]
        r.pop("_top")
        r["recall_vs_linear"] = float(np.mean(overlap))
        report["backends"][be] = r
    for be, r in report["backends"].items():
        print(f"[eval] backend {be:<7} P@{k}={r['p_at_k']:.3f} recall@{k} so voi linear={r['recall_vs_linear']:.3f} "
              f"{r['ms_per_query']:.2f} ms/truy van", flush=True)
    try:
        report["index_recall"] = index_recall_breakdown(searcher, sub, k)
        print(f"[eval] nguyen nhan mat recall: {report['index_recall']}", flush=True)
    except RuntimeError as e:
        print(f"[eval] index_recall: {e}")

    report["feedback"] = evaluate_feedback(searcher, sub, genus, k)
    fb = report["feedback"]
    print(f"[eval] phan hoi lien quan: P@{k} {fb['p_at_k_before']:.3f} -> {fb['p_at_k_after']:.3f}; chi anh chua "
          f"danh dau {fb['p_at_k_before_residual']:.3f} -> {fb['p_at_k_after_residual']:.3f} "
          f"({fb['n_queries']} truy van co nhan)", flush=True)

    report["holdout"] = evaluate_holdout(searcher, counts, authors, k)
    ho = report["holdout"]
    if ho:
        print(f"[eval] {ho['n_queries']} anh ngoai CSDL: P@{k}={ho['p_at_k']:.3f}; tren {ho['n_genus_present']} anh co chi "
              f"trong CSDL {ho['p_at_k_present']:.3f} (khac tac gia {ho['p_at_k_other_author_present']:.3f})", flush=True)

    config.RESULTS_DIR.mkdir(exist_ok=True)
    out = config.RESULTS_DIR / "evaluation.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[eval] ghi {out}")
    return report


if __name__ == "__main__":
    run()
