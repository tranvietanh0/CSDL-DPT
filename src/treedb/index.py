"""Chuẩn hóa đặc trưng, tính khoảng cách và tạo các chỉ mục chọn ứng viên.

Dùng L1, L2 hoặc cosine theo từng bộ. Các bộ dùng L2 được chuẩn hóa z-score theo chiều.
Chia khoảng cách cho scale của từng bộ trước khi cộng có trọng số.
Cây k-d, cây R, cây tứ phân và K-means chọn ứng viên để xếp hạng lại.
"""
from __future__ import annotations

import pickle
from datetime import datetime

import numpy as np
from scipy.spatial import cKDTree

from . import config, db
from .spatial import QuadTree, RTree

# Hằng số dương nhỏ dùng để tránh chia cho 0.
EPS = 1e-8
# Tên của bốn chỉ mục lưu trong SQLite.
INDEX_KDTREE = "kdtree_pca"
INDEX_KMEANS = "kmeans"
INDEX_RTREE = "rtree_pca"
INDEX_QUADTREE = "quadtree_pca"


# Tính khoảng cách từ vector truy vấn đến các hàng trong ma trận ứng viên.
# L1 là tổng độ lệch tuyệt đối, dùng cho đặc trưng màu.
# L2 là căn tổng bình phương độ lệch, dùng sau z-score cho hình dạng và kết cấu.
# Khoảng cách cosine bằng 1 trừ độ tương đồng cosine, dùng cho embedding.
# Dùng phép toán NumPy để tính đồng thời trên nhiều ứng viên.
def distance(metric: str, q: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Tính khoảng cách từ vector q có d chiều tới từng hàng của ma trận X kích thước N × d."""
    if metric == "l1":
        return np.abs(X - q).sum(axis=1)
    if metric == "l2":
        return np.sqrt(((X - q) ** 2).sum(axis=1))
    if metric == "cosine":
        qn = q / (np.linalg.norm(q) + EPS)
        Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + EPS)
        return 1.0 - Xn @ qn
    raise ValueError(f"metric khong ho tro: {metric}")


# Tính thống kê chuẩn hóa của một bộ để lưu vào feature_stats.
# Mean và std là trung bình và độ lệch chuẩn theo từng chiều dùng cho z-score.
# Các chiều có thể dùng thang rất khác nhau, chẳng hạn moment Hu và tỷ lệ diện tích.
# Chuẩn hóa giúp giảm việc một chiều lấn át khoảng cách L2 vì thang giá trị lớn.
# Scale là khoảng cách trung bình ước lượng từ 4.000 cặp ngẫu nhiên, bỏ cặp trùng ảnh.
# Chia cho scale để đưa các khoảng cách về thang tương đương trước khi kết hợp.
# Dùng std bằng 1 khi chiều gần như hằng số để tránh chia cho 0.
def fit_stats(X: np.ndarray, metric: str, n_pairs: int = 4000, seed: int = 0) -> dict[str, np.ndarray]:
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std < 1e-6] = 1.0
    Xp = (X - mean) / std if metric == "l2" else X
    rng = np.random.default_rng(seed)
    n = len(X)
    a = rng.integers(0, n, n_pairs)
    b = rng.integers(0, n, n_pairs)
    keep = a != b
    d = np.array([distance(metric, Xp[i], Xp[j:j + 1])[0] for i, j in zip(a[keep], b[keep])])
    scale = np.array([max(float(d.mean()), EPS)], np.float32)
    return {"mean": mean, "std": std, "scale": scale}


class FeatureSpace:
    """Nạp vector vào bộ nhớ để tính khoảng cách kết hợp theo trọng số."""

    def __init__(self, conn, sets: list[str] | None = None, weights: dict | None = None):
        self.conn = conn
        # Đọc danh mục bộ, ma trận vector và các thống kê chuẩn hóa.
        # Tính và lưu thống kê nếu CSDL chưa có đầy đủ giá trị cần thiết.
        available = {s["set_name"]: s for s in db.list_feature_sets(conn)}
        self.sets = [s for s in (sets or list(available)) if s in available]
        if not self.sets:
            raise RuntimeError("CSDL chua co bo dac trung nao - hay chay scripts/extract_features.py")
        self.metric = {s: available[s]["metric"] for s in self.sets}
        self.layout = {s: available[s]["layout"] for s in self.sets}
        self.set_weights(weights)
        self.ids: np.ndarray | None = None
        self.X: dict[str, np.ndarray] = {}
        self.stats: dict[str, dict[str, np.ndarray]] = {}
        for s in self.sets:
            ids, X = db.get_feature_matrix(conn, s)
            if self.ids is None:
                self.ids = ids
            elif not np.array_equal(ids, self.ids):
                raise RuntimeError(f"Bo '{s}' co tap anh khac cac bo con lai - hay trich rut lai")
            self.X[s] = X
            st = db.get_stats(conn, s)
            if not all(k in st for k in ("mean", "std", "scale")):
                st = fit_stats(X, self.metric[s])
                for k, v in st.items():
                    db.put_stat(conn, s, k, v)
            self.stats[s] = st
        # Giữ sẵn ma trận đã chuẩn hóa để dùng lại giữa các truy vấn.
        # Ánh xạ mã ảnh tới vị trí hàng trong các ma trận.
        self.Xp = {s: self.prep(s, self.X[s]) for s in self.sets}
        self.pos = {int(i): k for k, i in enumerate(self.ids)}

    # Trọng số.
    # Chuẩn hóa trọng số các bộ đang dùng để tổng bằng 1.
    def set_weights(self, weights: dict | None):
        w = {s: float((weights or config.DEFAULT_WEIGHTS).get(s, 0.0)) for s in self.sets}
        tot = sum(w.values())
        if tot <= 0:
            w = {s: 1.0 for s in self.sets}
            tot = float(len(self.sets))
        self.weights = {s: v / tot for s, v in w.items()}

    # Chuẩn hóa vector.
    # Áp dụng z-score cho các bộ dùng L2.
    def prep(self, s: str, v: np.ndarray) -> np.ndarray:
        if self.metric[s] == "l2":
            return (v - self.stats[s]["mean"]) / self.stats[s]["std"]
        return v

    def scale(self, s: str) -> float:
        return float(self.stats[s]["scale"][0])

    # Khoảng cách.
    # Tính khoảng cách thô đến các hàng ứng viên. Dùng toàn bộ ma trận nếu rows là None.
    def set_distances(self, s: str, qvec: np.ndarray, rows: np.ndarray | None = None) -> np.ndarray:
        X = self.Xp[s] if rows is None else self.Xp[s][rows]
        return distance(self.metric[s], self.prep(s, qvec.astype(np.float32)), X)

    def combined_distances(self, feats: dict[str, np.ndarray], rows: np.ndarray | None = None) -> dict:
        # Kết hợp các bộ đặc trưng thành một khoảng cách tổng D.
        # Khoảng cách chuẩn hóa của mỗi bộ bằng khoảng cách thô chia scale.
        # Tính D bằng tổng các khoảng cách chuẩn hóa nhân trọng số.
        # Mô-đun search.py dùng D để xếp hạng và tính điểm 1 / (1 + D).
        """Trả về khoảng cách thô, khoảng cách chuẩn hóa theo từng bộ và tổng có trọng số."""
        raw, norm = {}, {}
        n = len(self.ids) if rows is None else len(rows)
        combined = np.zeros(n, np.float64)
        for s in self.sets:
            if s not in feats:
                continue
            raw[s] = self.set_distances(s, feats[s], rows)
            norm[s] = raw[s] / self.scale(s)
            combined += self.weights[s] * norm[s]
        return {"raw": raw, "norm": norm, "combined": combined}

    # Không gian nhúng dùng cho chỉ mục.
    # Nối các bộ đã tiền xử lý, nhân từng khối với căn trọng số rồi chia scale.
    # Chuẩn hóa vector cosine theo độ dài. Khoảng cách Euclid trong không gian này xấp xỉ D.
    def embed(self, feats: dict[str, np.ndarray]) -> np.ndarray:
        parts = []
        for s in self.sets:
            v = self.prep(s, feats[s].astype(np.float32))
            if self.metric[s] == "cosine":
                v = v / (np.linalg.norm(v) + EPS)
            parts.append(np.sqrt(self.weights[s]) / self.scale(s) * v)
        return np.concatenate(parts).astype(np.float32)

    def embed_matrix(self) -> np.ndarray:
        parts = []
        for s in self.sets:
            V = self.Xp[s]
            if self.metric[s] == "cosine":
                V = V / (np.linalg.norm(V, axis=1, keepdims=True) + EPS)
            parts.append(np.sqrt(self.weights[s]) / self.scale(s) * V)
        return np.concatenate(parts, axis=1).astype(np.float32)


# ---------------------------------------------------------------------------------------
# Xây dựng các chỉ mục.
# ---------------------------------------------------------------------------------------
class PCA:
    """Giảm chiều bằng phân tích thành phần chính, tính qua SVD của NumPy."""

    def __init__(self, n_components: int):
        self.n_components = n_components

    # Trừ trung bình rồi giữ các hướng biến thiên chính từ các hàng đầu của vt.
    # Ghi tỷ lệ phương sai của mỗi hướng PCA được giữ lại.
    def fit(self, X: np.ndarray):
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        _u, s, vt = np.linalg.svd(Xc, full_matrices=False)
        self.components_ = vt[:self.n_components]
        var = s ** 2 / max(len(X) - 1, 1)
        self.explained_variance_ratio_ = var[:self.n_components] / var.sum()
        return self

    # Chiếu dữ liệu đã trừ trung bình lên các thành phần chính.
    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) @ self.components_.T


def kmeans(X: np.ndarray, k: int, n_init: int = 10, max_iter: int = 100, seed: int = 0):
    """Chạy thuật toán Lloyd với khởi tạo k-means++.

    Gán các điểm vào tâm gần nhất, cập nhật tâm theo trung bình rồi lặp đến khi hội tụ hoặc hết lượt.
    Thử n_init lần và giữ kết quả có tổng bình phương khoảng cách tới tâm nhỏ nhất.
    """
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        centers = np.empty((k, X.shape[1]), np.float64)
        centers[0] = X[rng.integers(len(X))]
        d2 = ((X - centers[0]) ** 2).sum(axis=1)
        for j in range(1, k):                                  # Khởi tạo tâm cụm theo k-means++.
            probs = d2 / d2.sum() if d2.sum() > 0 else np.full(len(X), 1 / len(X))
            centers[j] = X[rng.choice(len(X), p=probs)]
            d2 = np.minimum(d2, ((X - centers[j]) ** 2).sum(axis=1))
        labels = None
        for _it in range(max_iter):
            dist = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            new_labels = dist.argmin(axis=1)
            if labels is not None and np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for j in range(k):
                m = labels == j
                if m.any():
                    centers[j] = X[m].mean(axis=0)
        inertia = float(dist[np.arange(len(X)), labels].sum())
        if best is None or inertia < best[2]:
            best = (centers.copy(), labels.copy(), inertia)
    return best


# Xây bốn chỉ mục và lưu dữ liệu cần nạp lại vào SQLite.
# Dùng PCA cho ba cấu trúc cây và không gian nhúng đầy đủ cho K-means.
def build_indexes(conn, space: FeatureSpace, k: int = config.KMEANS_K,
                  pca_dim: int = config.KDTREE_PCA_DIM, seed: int = 0) -> dict:
    E = space.embed_matrix().astype(np.float64)
    n_comp = int(min(pca_dim, E.shape[1], max(1, E.shape[0] - 1)))
    pca = PCA(n_comp).fit(E)
    Z = pca.transform(E).astype(np.float32)
    meta_kd = {"pca_dim": n_comp, "explained_variance": float(pca.explained_variance_ratio_.sum()),
               "n": int(len(Z)), "sets": space.sets, "weights": space.weights,
               "built_at": datetime.now().isoformat(timespec="seconds")}
    db.put_index(conn, INDEX_KDTREE, "kdtree", pickle.dumps({"pca": pca, "Z": Z, "ids": space.ids}), meta_kd)
    metas = {"kdtree": meta_kd}
    for name, kind, dim in ((INDEX_RTREE, "rtree", config.RTREE_PCA_DIM), (INDEX_QUADTREE, "quadtree", 2)):
        dim = min(dim, n_comp)
        tree = (RTree if kind == "rtree" else QuadTree)(Z[:, :dim])
        metas[kind] = {"pca_dim": dim, "explained_variance": float(pca.explained_variance_ratio_[:dim].sum()),
                       "n_leaves": tree.n_leaves,
                       ("height" if kind == "rtree" else "depth"): tree.height if kind == "rtree" else tree.depth,
                       "built_at": meta_kd["built_at"]}
        db.put_index(conn, name, kind, pickle.dumps({"pca": pca, "Z": Z[:, :dim], "ids": space.ids}), metas[kind])

    # Lưu tâm và nhãn cụm vào indexes và image_clusters.
    centers, labels, inertia = kmeans(E, min(k, len(E)), seed=seed)
    labels = labels.astype(int)
    sizes = np.bincount(labels, minlength=len(centers)).tolist()
    meta_km = {"k": int(len(centers)), "inertia": inertia, "sizes": sizes, "n": int(len(E)),
               "sets": space.sets, "weights": space.weights,
               "built_at": datetime.now().isoformat(timespec="seconds")}
    db.put_index(conn, INDEX_KMEANS, "kmeans",
                 pickle.dumps({"centroids": centers.astype(np.float32), "ids": space.ids, "labels": labels}),
                 meta_km)
    db.set_clusters(conn, INDEX_KMEANS, [(int(i), int(c)) for i, c in zip(space.ids, labels)])
    return {**metas, "kmeans": meta_km}


class KDTreeIndex:
    """Dùng scipy cKDTree để tìm láng giềng trên tọa độ PCA."""

    def __init__(self, conn):
        loaded = db.get_index(conn, INDEX_KDTREE)
        if loaded is None:
            raise RuntimeError("Chua co chi muc kd-tree - hay chay scripts/build_index.py")
        payload, self.meta = loaded
        obj = pickle.loads(payload)
        self.pca, self.Z, self.ids = obj["pca"], obj["Z"], obj["ids"]
        self.tree = cKDTree(self.Z)

    def candidates(self, space: FeatureSpace, feats: dict, n: int = config.CANDIDATE_POOL) -> dict:
        # Chiếu truy vấn lên PCA rồi lấy tối đa n láng giềng gần nhất.
        # Searcher tính lại D trên các ứng viên do chỉ mục trả về.
        z = self.pca.transform(space.embed(feats)[None, :]).astype(np.float32)[0]
        d, idx = self.tree.query(z, k=min(n, len(self.Z)))
        idx = np.atleast_1d(idx)
        return {"rows": idx, "ids": self.ids[idx], "tree_dist": np.atleast_1d(d), "z": z}


class SpatialIndex:
    """Dùng cây R hoặc cây tứ phân trên những thành phần PCA đầu tiên."""

    def __init__(self, conn, name: str):
        loaded = db.get_index(conn, name)
        if loaded is None:
            raise RuntimeError(f"Chua co chi muc {name} - hay chay scripts/build_index.py")
        payload, self.meta = loaded
        obj = pickle.loads(payload)
        self.pca, self.Z, self.ids = obj["pca"], obj["Z"], obj["ids"]
        self.tree = (RTree if name == INDEX_RTREE else QuadTree)(self.Z)

    def candidates(self, space: FeatureSpace, feats: dict, n: int = config.CANDIDATE_POOL) -> dict:
        z = self.pca.transform(space.embed(feats)[None, :])[0, :self.Z.shape[1]]
        # Tìm các láng giềng theo khoảng cách Euclid trong không gian của cây.
        idx, d, visited = self.tree.knn(z, n)
        return {"rows": idx, "ids": self.ids[idx], "tree_dist": d, "nodes_visited": visited, "z": z}


class KMeansIndex:
    """Tìm các cụm K-means có tâm gần truy vấn để chọn ứng viên."""

    def __init__(self, conn):
        loaded = db.get_index(conn, INDEX_KMEANS)
        if loaded is None:
            raise RuntimeError("Chua co chi muc k-means - hay chay scripts/build_index.py")
        payload, self.meta = loaded
        obj = pickle.loads(payload)
        self.centroids, self.ids, self.labels = obj["centroids"], obj["ids"], obj["labels"]

    def candidates(self, space: FeatureSpace, feats: dict, n: int = config.CANDIDATE_POOL,
                   min_clusters: int = config.KMEANS_MIN_CLUSTERS) -> dict:
        e = space.embed(feats)
        # Duyệt các cụm theo khoảng cách tới tâm và gom ảnh tới khi đủ ứng viên.
        cd = np.sqrt(((self.centroids - e) ** 2).sum(axis=1))
        order = np.argsort(cd)
        rows: list[int] = []
        used = []
        for c in order:                       # Luôn xét ít nhất min_clusters cụm nếu có đủ.
            rows += np.where(self.labels == c)[0].tolist()
            used.append(int(c))
            if len(rows) >= n and len(used) >= min_clusters:
                break
        rows = np.array(rows, dtype=int)
        return {"rows": rows, "ids": self.ids[rows], "clusters": used,
                "centroid_dist": {int(c): float(cd[c]) for c in order}}
