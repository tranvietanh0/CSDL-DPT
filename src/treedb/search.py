"""Tìm ảnh tương đồng theo nội dung và trả về các giá trị trung gian.

Chuẩn hóa ảnh, tách nền và trích đặc trưng như khi dựng CSDL.
Chọn ứng viên, tính khoảng cách từng bộ, kết hợp theo trọng số và trả về top-K.
Searcher phục vụ giao diện web, dòng lệnh, đánh giá và tạo hình báo cáo.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from . import config, db
from .features import extract_all, load_rgb, split_blocks
from .feedback import apply_feedback
from .index import INDEX_QUADTREE, INDEX_RTREE, FeatureSpace, KDTreeIndex, KMeansIndex, SpatialIndex
from .segment import remove_background

# Quét toàn bộ hoặc chọn ứng viên bằng một trong bốn chỉ mục.
BACKENDS = ("linear", "kdtree", "rtree", "quadtree", "kmeans")
FILTER_FIELDS = ("genus", "group_label", "license")   # Các trường siêu dữ liệu được phép dùng làm bộ lọc.
# Các khối biểu đồ được chuẩn hóa lại sau khi áp dụng Rocchio.
HIST_BLOCKS = {"hsv_grid", "hsv_fg", "hsv_cum", "pwh"}


# Đổi khoảng cách thành điểm tương đồng. D bằng 0 cho điểm 1.
def similarity_from_distance(d: np.ndarray | float):
    return 1.0 / (1.0 + d)


# Nạp vector vào bộ nhớ khi tạo bộ tìm kiếm. Chỉ mục được nạp ở lần dùng đầu.
class Searcher:
    def __init__(self, conn=None, sets: list[str] | None = None, weights: dict | None = None):
        self.conn = conn or db.connect()
        self.space = FeatureSpace(self.conn, sets, weights)
        self._kd: KDTreeIndex | None = None
        self._km: KMeansIndex | None = None
        self._spatial: dict[str, SpatialIndex] = {}
        self._meta: dict[int, dict] | None = None

    # Nạp chỉ mục theo nhu cầu.
    @property
    def kd(self) -> KDTreeIndex:
        if self._kd is None:
            self._kd = KDTreeIndex(self.conn)
        return self._kd

    @property
    def km(self) -> KMeansIndex:
        if self._km is None:
            self._km = KMeansIndex(self.conn)
        return self._km

    def spatial(self, name: str) -> SpatialIndex:
        if name not in self._spatial:
            self._spatial[name] = SpatialIndex(self.conn, name)
        return self._spatial[name]

    @property
    def meta(self) -> dict[int, dict]:
        if self._meta is None:
            self._meta = db.get_images(self.conn, [int(i) for i in self.space.ids])
        return self._meta

    def filter_values(self) -> dict[str, list[str]]:
        """Liệt kê các giá trị có thể chọn trong bộ lọc giao diện."""
        return {f: sorted({str(m.get(f) or "") for m in self.meta.values()} - {""}) for f in FILTER_FIELDS}

    # Giữ các ứng viên thỏa điều kiện siêu dữ liệu.
    def _match(self, rows: np.ndarray, filters: dict | None) -> np.ndarray:
        if not filters:
            return rows
        keep = [r for r in rows if all(not vals or str(self.meta[int(self.space.ids[r])].get(f) or "") in vals
                                       for f, vals in filters.items())]
        return np.array(keep, dtype=int)

    # Xử lý truy vấn.
    def query(self, image, top_k: int = config.TOP_K, backend: str = "linear", weights: dict | None = None,
              exclude_ids: set[int] | None = None, log: bool = True, filters: dict | None = None) -> dict:
        """Nhận đường dẫn ảnh hoặc mảng RGB uint8 và trả về kết quả kèm dữ liệu trung gian."""
        t_all = time.perf_counter()
        timing: dict[str, float] = {}
        if weights:
            self.space.set_weights(weights)

        t0 = time.perf_counter()
        # Đọc và chuẩn hóa nếu đầu vào là đường dẫn. Với mảng, chỉ ép kiểu uint8.
        if isinstance(image, (str, Path)):
            path, rgb = str(image), load_rgb(image)
        else:
            path, rgb = "<array>", np.asarray(image, dtype=np.uint8)
        timing["load_normalize"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        # Tách nền bằng hàm dùng chung với bước dựng CSDL.
        orig = rgb
        rgb, mask, cut, _ = remove_background(orig)
        timing["remove_background"] = (time.perf_counter() - t0) * 1000

        # Trích các bộ đang dùng, với mặt nạ hình bao cho hình dạng và mặt nạ điểm ảnh cho màu, kết cấu.
        feats_full, t_ext = extract_all(rgb, mask, sets=self.space.sets, with_timing=True, pixel_mask=cut)
        timing.update({f"extract_{k}": v for k, v in t_ext.items()})
        feats = {s: v for s, (v, _) in feats_full.items()}

        # Chọn ứng viên, tính khoảng cách và gắn thông tin trung gian để hiển thị.
        result = self._rank(feats, top_k, backend, exclude_ids, timing, filters)
        result.update({
            "query": {"path": path, "original": orig, "rgb": rgb, "mask": mask, "mask_coverage": float(mask.mean()),
                      "features": {s: {"vector": v, "layout": lay, "blocks": split_blocks(v, lay)}
                                   for s, (v, lay) in feats_full.items()}},
        })
        result["timing_ms"]["total"] = (time.perf_counter() - t_all) * 1000
        # Ghi nhật ký nếu bên gọi bật log.
        if log:
            db.log_query(self.conn, path, backend, self.space.weights, top_k,
                         [{"rank": r["rank"], "image_id": r["image_id"], "similarity": r["similarity"]}
                          for r in result["results"]], result["timing_ms"]["total"])
        return result

    def query_by_id(self, image_id: int, top_k: int = config.TOP_K, backend: str = "linear",
                    weights: dict | None = None, exclude_self: bool = True, filters: dict | None = None,
                    exclude_ids: set[int] | None = None) -> dict:
        """Truy vấn bằng đặc trưng đã lưu của một ảnh trong CSDL.
        exclude_ids cho phép bỏ thêm ảnh, chẳng hạn ứng viên cùng tác giả khi đánh giá.
        """
        if weights:
            self.space.set_weights(weights)
        # Mặc định bỏ chính ảnh truy vấn để đánh giá theo cách bỏ-một.
        row = self.space.pos[int(image_id)]
        feats = {s: self.space.X[s][row] for s in self.space.sets}
        excl = ({int(image_id)} if exclude_self else set()) | set(exclude_ids or ())
        excl = excl or None
        result = self._rank(feats, top_k, backend, excl, {}, filters)
        result["query"] = {"image_id": int(image_id), "features": {s: {"vector": v} for s, v in feats.items()}}
        return result

    def refine(self, result: dict, relevant_ids: list[int], nonrelevant_ids: list[int], top_k: int = config.TOP_K,
               backend: str = "linear", exclude_ids: set[int] | None = None, filters: dict | None = None) -> dict:
        """Xếp hạng lại bằng vector truy vấn đã cập nhật theo phản hồi Rocchio."""
        # Dịch vector về các ảnh đánh dấu liên quan và ra xa các ảnh không liên quan.
        feats = {s: f["vector"] for s, f in result["query"]["features"].items()}
        new = apply_feedback(self.space, feats, relevant_ids, nonrelevant_ids, HIST_BLOCKS)
        out = self._rank(new, top_k, backend, exclude_ids, {}, filters)
        out["query"] = {**result["query"], "features": {s: {**result["query"]["features"][s], "vector": v}
                                                        for s, v in new.items()}}
        out["feedback"] = {"relevant": list(map(int, relevant_ids)), "nonrelevant": list(map(int, nonrelevant_ids))}
        return out

    # Chọn ứng viên và xếp hạng.
    def _rank(self, feats: dict, top_k: int, backend: str, exclude_ids: set[int] | None, timing: dict,
              filters: dict | None = None) -> dict:
        if backend not in BACKENDS:
            raise ValueError(f"backend phai thuoc {BACKENDS}")
        t0 = time.perf_counter()
        index_info: dict = {}
        n_all = len(self.space.ids)
        # Quét tuyến tính xét toàn bộ CSDL. Chỉ mục trả về tập ứng viên nhỏ hơn.
        # Tăng kích thước tập ứng viên nếu bộ lọc siêu dữ liệu làm thiếu kết quả.
        pool = config.CANDIDATE_POOL + (len(exclude_ids) if exclude_ids else 0)
        while True:   # Dừng khi đã đủ kết quả theo bộ lọc hoặc đã xét hết CSDL.
            rows, index_info = self._candidates(backend, feats, pool)
            rows = self._match(rows, filters)
            if not filters or backend == "linear" or len(rows) >= top_k + len(exclude_ids or ()) or pool >= n_all:
                break
            pool = min(pool * 2, n_all)
        if exclude_ids:
            keep = np.array([int(self.space.ids[r]) not in exclude_ids for r in rows], bool)
            rows = rows[keep]
        timing["candidates"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        # Tính D cho từng ứng viên, sắp tăng dần và lấy top_k.
        dist = self.space.combined_distances(feats, rows)
        order = np.argsort(dist["combined"], kind="stable")[:top_k]
        timing["distance_rank"] = (time.perf_counter() - t0) * 1000

        ids = [int(self.space.ids[rows[o]]) for o in order]
        meta = db.get_images(self.conn, ids)
        # Kèm khoảng cách thô, khoảng cách chuẩn hóa và đóng góp của mỗi bộ trong kết quả.
        results = []
        for rank, o in enumerate(order, start=1):
            iid = int(self.space.ids[rows[o]])
            D = float(dist["combined"][o])
            results.append({
                "rank": rank, "image_id": iid, "filename": meta[iid]["filename"], "path": str(db.image_file(meta[iid])),
                "genus": meta[iid].get("genus") or "", "group": meta[iid].get("group_label") or "",
                "distance": D, "similarity": float(similarity_from_distance(D)),
                "per_set": {s: {"raw": float(dist["raw"][s][o]), "norm": float(dist["norm"][s][o]),
                                "weight": self.space.weights[s],
                                "contrib": float(self.space.weights[s] * dist["norm"][s][o])}
                            for s in dist["raw"]},
            })
        return {"backend": backend, "weights": dict(self.space.weights), "sets": list(self.space.sets),
                "filters": {k: sorted(v) for k, v in (filters or {}).items() if v},
                "n_candidates": int(len(rows)), "n_database": int(len(self.space.ids)),
                "index_info": index_info, "timing_ms": timing, "results": results,
                "all_distances": {"rows": rows, "combined": dist["combined"]}}


    # Trả về các vị trí hàng ứng viên và thông tin phục vụ giải thích chỉ mục.
    def _candidates(self, backend: str, feats: dict, pool: int) -> tuple[np.ndarray, dict]:
        if backend == "linear":
            return np.arange(len(self.space.ids)), {}
        if backend == "kmeans":
            c = self.km.candidates(self.space, feats, pool)
            return c["rows"], {"clusters_used": c["clusters"], "centroid_dist": c["centroid_dist"],
                               "candidate_ids": c["ids"].tolist()}
        if backend == "kdtree":
            c, meta = self.kd.candidates(self.space, feats, pool), self.kd.meta
        else:
            idx = self.spatial(INDEX_RTREE if backend == "rtree" else INDEX_QUADTREE)
            c, meta = idx.candidates(self.space, feats, pool), idx.meta
        info = {"pca_dim": meta["pca_dim"], "candidate_ids": c["ids"].tolist(), "tree_dist": c["tree_dist"].tolist()}
        if "nodes_visited" in c:
            info["nodes_visited"] = c["nodes_visited"]
        return np.asarray(c["rows"], dtype=int), info


def explain(result: dict) -> str:
    """Định dạng kết quả thành bảng văn bản dùng trong dòng lệnh và báo cáo."""
    lines = []
    q = result.get("query", {})
    if "path" in q:
        lines.append(f"Anh truy van: {q['path']}  (ti le vung cay: {q['mask_coverage']:.2%})")
    lines.append(f"Backend: {result['backend']}  | ung vien: {result['n_candidates']}/{result['n_database']}"
                 f"  | trong so: " + ", ".join(f"{s}={w:.2f}" for s, w in result["weights"].items()))
    if q.get("features"):
        for s, f in q["features"].items():
            v = f["vector"]
            lines.append(f"  dac trung [{s}] dim={v.size}: " + ", ".join(f"{n}({d})" for n, d in f["layout"]))
    hdr = f"{'#':>2} {'anh':<14} {'chi':<12} {'sim':>6} {'D':>7} | " + " ".join(f"{s:>9}" for s in result["sets"])
    lines.append(hdr)
    for r in result["results"]:
        per = " ".join(f"{r['per_set'][s]['norm']:>9.3f}" for s in result["sets"] if s in r["per_set"])
        lines.append(f"{r['rank']:>2} {r['filename']:<14} {r['genus'][:12]:<12} {r['similarity']:>6.3f} "
                     f"{r['distance']:>7.3f} | {per}")
    t = result["timing_ms"]
    lines.append("Thoi gian (ms): " + ", ".join(f"{k}={v:.1f}" for k, v in t.items()))
    return "\n".join(lines)


def to_jsonable(result: dict) -> dict:
    """Bỏ các mảng lớn và đổi các giá trị đặc trưng sang dạng ghi được vào JSON."""
    out = {k: v for k, v in result.items() if k not in ("all_distances",)}
    q = dict(result.get("query", {}))
    for k in ("original", "rgb", "mask"):
        q.pop(k, None)
    if "features" in q:
        q["features"] = {s: {"dim": int(f["vector"].size), "layout": f.get("layout"),
                             "blocks": {n: [round(float(x), 5) for x in b] for n, b in f.get("blocks", {}).items()}}
                         for s, f in q["features"].items()}
    out["query"] = q
    return out
