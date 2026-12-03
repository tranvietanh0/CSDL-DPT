"""Danh gia he thong tim kiem (leave-one-out tren cac anh co nhan chi/loai).

Do do:
  P@K   : ti le anh trong top-K cung chi (genus) voi anh truy van
  P@1   : anh dau tien co cung chi hay khong
  AP@K  : average precision trong top-K (mAP = trung binh tren cac truy van)
  P@K (nhom): ti le anh trong top-K cung nhom hinh thai (la rong / la kim)
  P@K khac tac gia: nhu P@K nhung loai khoi ket qua moi anh cung tac gia voi anh truy van (thuong la cung mot cay,
                    chup o goc khac) -> uoc luong do chinh xac khi tra cuu mot cay hoan toan moi
So sanh: tung bo dac trung rieng le, ket hop, trong so deu; backend linear / kd-tree / cay R / cay tu phan / k-means
(recall so voi linear, thoi gian, nguyen nhan mat recall); phan hoi lien quan mo phong (1 vong Rocchio, anh cung chi
trong top-K = lien quan; do ca tren ket qua moi lan tren phan con lai chua danh dau); P@K tren cac anh truy van thu
nam ngoai CSDL (data/queries).
"""
from __future__ import annotations

import csv
import json
import time
from collections import Counter

import numpy as np

from . import config, db
from .search import Searcher

MIN_PER_GENUS = 5


def _labels(conn):
    imgs = db.list_images(conn)
    genus = {int(r["image_id"]): (r.get("genus") or "") for r in imgs}
    group = {int(r["image_id"]): (r.get("group_label") or "unknown") for r in imgs}
    return genus, group


def _authors(conn) -> dict[int, str]:
    return {int(r["image_id"]): (r.get("author") or "").strip() for r in db.list_images(conn)}


def same_author_ids(author: str, authors: dict[int, str]) -> set[int]:
    """Anh trong CSDL cung tac gia (tac gia rong = khong ro -> khong loai gi)."""
    return {i for i, a in authors.items() if a and a == author.strip()} if author.strip() else set()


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
    if authors is not None:   # lan chay thu hai, khong tinh vao thoi gian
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
    """Mo phong nguoi dung: sau truy van dau, danh dau anh cung chi la lien quan, khac chi la khong lien quan,
    truy van lai 1 lan bang Rocchio.

    p_at_k_before / after          : P@K cua top-K truoc / sau phan hoi (ket qua sau co the chua lai anh da danh dau).
    p_at_k_before / after_residual : chi tinh anh CHUA duoc danh dau - truoc = hang K+1..2K cua truy van dau,
                                     sau = top-K cua truy van moi khi loai moi anh da danh dau (cach do "residual
                                     collection" chuan cho phan hoi lien quan, khong cong diem cho anh nguoi dung da thay).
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
    """Vi sao chi muc khong giu 100% top-K cua quet tuyen tinh? Tach ba nguyen nhan:
    - tree_exact : cay k-d / cay R co tra dung `pool` lang gieng gan nhat trong khong gian PCA cua chung khong
                   (neu dung, cau truc cay khong lam mat ket qua);
    - recall_pca / recall_full_embedding: ti le top-K cua D nam trong `pool` lang gieng Euclid tren PCA / tren khong
                   gian nhung day du (khong PCA) - phan chenh lech do giam chieu, phan con lai do Euclid trong khong gian
                   nhung chi xap xi D (D cong khoang cach L1 va cosine);
    - recall_pca_big_pool: nhu recall_pca nhung lay `big_pool` ung vien."""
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
    """P@K tren cac anh truy van thu nam ngoai CSDL (data/queries): ca quy trinh truc tuyen (chuan hoa, tach nen,
    trich rut), quet tuyen tinh, trong so mac dinh. Anh ket qua chua co nhan chi bi tinh la sai (can duoi)."""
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


def run(k: int = config.TOP_K, n_backend_queries: int = 150, seed: int = 0) -> dict:
    conn = db.connect()
    searcher = Searcher(conn)
    genus, group = _labels(conn)
    authors = _authors(conn)
    counts = Counter(g for g in genus.values() if g)
    eligible = sorted(g for g, c in counts.items() if c >= MIN_PER_GENUS)
    queries = sorted(i for i, g in genus.items() if g in eligible and i in searcher.space.pos)
    n_db = len(searcher.space.ids)
    # co so ngau nhien: xac suat 1 anh ngau nhien cung chi voi truy van
    rand_p = float(np.mean([(counts[genus[q]] - 1) / (n_db - 1) for q in queries])) if queries else 0.0
    grp_counts = Counter(group[i] for i in searcher.space.ids.tolist())
    rand_grp = float(np.mean([(grp_counts[group[q]] - 1) / (n_db - 1) for q in queries])) if queries else 0.0
    rand_other = []   # ngau nhien khi da loai anh cung tac gia
    for q in queries:
        same = same_author_ids(authors[q], authors) | {q}
        pool = n_db - len(same)
        hit = counts[genus[q]] - sum(1 for i in same if genus.get(i) == genus[q])
        rand_other.append(hit / max(pool, 1))
    n_same = sum(1 for q in queries if same_author_ids(authors[q], authors) - {q})

    sets = searcher.space.sets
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

    # so sanh backend voi cau hinh mac dinh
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
