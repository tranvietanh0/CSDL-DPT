"""Cài đặt cây R và cây tứ phân vùng điểm để lấy ứng viên trên tọa độ PCA.

Cây R nạp lô bằng STR và lưu hộp bao nhỏ nhất tại mỗi nút.
Cây tứ phân chia ô thành bốn phần nếu vượt sức chứa và còn dưới độ sâu tối đa.
Cả hai tìm k láng giềng bằng hàng đợi ưu tiên theo khoảng cách nhỏ nhất từ truy vấn tới vùng của nút.
"""
from __future__ import annotations

import heapq
import math

import numpy as np

LEAF_SIZE = 16       # Sức chứa tối đa của lá và số con tối đa của nút cây R.
QUAD_CAPACITY = 8    # Sức chứa của một ô cây tứ phân trước khi chia.
QUAD_MAX_DEPTH = 16


def _mindist(q: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    """Tính khoảng cách Euclid nhỏ nhất từ q tới hộp [lo, hi]. Điểm trong hộp có khoảng cách bằng 0."""
    d = np.maximum(lo - q, 0) + np.maximum(q - hi, 0)
    return float(np.sqrt((d * d).sum()))


def _knn(root, q: np.ndarray, Z: np.ndarray, k: int, children, box, points) -> tuple[np.ndarray, np.ndarray, int]:
    """Tìm k láng giềng theo thứ tự ưu tiên và trả về chỉ số, khoảng cách, số nút đã xét."""
    # Sắp các nút chưa mở theo cận dưới khoảng cách tới truy vấn.
    # Lưu k điểm tốt nhất và truy cập nhanh điểm xa nhất trong số đó.
    heap = [(0.0, 0, root)]
    best: list[tuple[float, int]] = []     # Dùng khoảng cách âm để mô phỏng hàng đợi ưu tiên cực đại.
    tie, visited = 1, 0
    while heap:
        dmin, _, node = heapq.heappop(heap)
        # Dừng khi cận dưới của nút gần nhất còn lại vượt khoảng cách dương lớn nhất đang giữ.
        if len(best) == k and dmin > -best[0][0]:
            break
        visited += 1
        # Tính khoảng cách chính xác tới từng điểm trong nút lá.
        pts = points(node)
        if pts is not None:
            if len(pts):
                d = np.sqrt(((Z[pts] - q) ** 2).sum(axis=1))
                for di, pi in zip(d, pts):
                    if len(best) < k:
                        heapq.heappush(best, (-float(di), int(pi)))
                    elif di < -best[0][0]:
                        heapq.heapreplace(best, (-float(di), int(pi)))
            continue
        # Đưa nút con vào hàng đợi cùng cận dưới khoảng cách tới hộp bao.
        for ch in children(node):
            lo, hi = box(ch)
            heapq.heappush(heap, (_mindist(q, lo, hi), tie, ch))
            tie += 1
    best.sort(key=lambda t: -t[0])
    return np.array([i for _, i in best], int), np.array([-d for d, _ in best]), visited


class RTree:
    """Cây R nạp lô STR. Mỗi nút chứa hai cận của hộp bao và các chỉ số điểm hoặc nút con."""

    def __init__(self, Z: np.ndarray, leaf_size: int = LEAF_SIZE):
        self.Z = np.asarray(Z, np.float64)
        self.leaf_size = leaf_size
        # Gom điểm thành lá bằng STR, rồi gom lá thành nút cha theo tâm hộp bao.
        # Lặp đến nút gốc. height là số tầng của cây.
        leaves = [self._node(idx, None) for idx in self._str_groups(np.arange(len(self.Z)), self.Z)]
        level, self.height = leaves, 1
        while len(level) > 1:
            centers = np.array([(n[0] + n[1]) / 2 for n in level])
            groups = self._str_groups(np.arange(len(level)), centers)
            level = [self._node(None, [level[i] for i in g]) for g in groups]
            self.height += 1
        self.root = level[0]
        self.n_leaves = len(leaves)

    def _str_groups(self, idx: np.ndarray, P: np.ndarray, axis: int = 0) -> list[np.ndarray]:
        """Chia các chỉ số điểm thành nhóm gần nhau, mỗi nhóm không quá leaf_size."""
        if len(idx) <= self.leaf_size:
            return [idx]
        d = P.shape[1]
        n_groups = math.ceil(len(idx) / self.leaf_size)
        slabs = max(1, math.ceil(n_groups ** (1 / max(d - axis, 1))))
        order = idx[np.argsort(P[idx, axis], kind="stable")]
        if axis == d - 1 or slabs == 1:
            return [order[i:i + self.leaf_size] for i in range(0, len(order), self.leaf_size)]
        per_slab = math.ceil(len(order) / slabs)
        out = []
        for i in range(0, len(order), per_slab):
            out += self._str_groups(order[i:i + per_slab], P, axis + 1)
        return out

    # Tính hộp bao từ các điểm hoặc từ hộp bao của các nút con.
    def _node(self, pts, kids):
        if pts is not None:
            return (self.Z[pts].min(axis=0), self.Z[pts].max(axis=0), pts)
        return (np.min([k[0] for k in kids], axis=0), np.max([k[1] for k in kids], axis=0), kids)

    def knn(self, q: np.ndarray, k: int):
        return _knn(self.root, np.asarray(q, np.float64), self.Z, min(k, len(self.Z)),
                    children=lambda n: n[2], box=lambda n: (n[0], n[1]),
                    points=lambda n: n[2] if isinstance(n[2], np.ndarray) else None)


class QuadTree:
    """Cây tứ phân vùng điểm trên hai trục đầu. Nút lưu hai cận, các điểm ở lá hoặc các nút con."""

    def __init__(self, Z2: np.ndarray, capacity: int = QUAD_CAPACITY):
        self.Z = np.asarray(Z2, np.float64)[:, :2]
        self.capacity = capacity
        lo, hi = self.Z.min(axis=0), self.Z.max(axis=0)
        # Nút gốc là hình vuông bao tất cả điểm.
        side = float((hi - lo).max()) or 1.0
        self.depth = 0
        self.n_leaves = 0
        self.root = self._build(np.arange(len(self.Z)), lo, lo + side, 0)

    def _build(self, idx: np.ndarray, lo: np.ndarray, hi: np.ndarray, depth: int):
        self.depth = max(self.depth, depth)
        if len(idx) <= self.capacity or depth >= QUAD_MAX_DEPTH:
            self.n_leaves += 1
            return [lo, hi, idx, []]
        # Chia tại trung điểm thành bốn ô, phân bổ điểm rồi dựng đệ quy.
        mid = (lo + hi) / 2
        P = self.Z[idx]
        kids = []
        for right in (False, True):
            for top in (False, True):
                m = ((P[:, 0] >= mid[0]) == right) & ((P[:, 1] >= mid[1]) == top)
                clo = np.array([mid[0] if right else lo[0], mid[1] if top else lo[1]])
                chi = np.array([hi[0] if right else mid[0], hi[1] if top else mid[1]])
                kids.append(self._build(idx[m], clo, chi, depth + 1))
        return [lo, hi, None, kids]

    def knn(self, q: np.ndarray, k: int):
        return _knn(self.root, np.asarray(q, np.float64)[:2], self.Z, min(k, len(self.Z)),
                    children=lambda n: n[3], box=lambda n: (n[0], n[1]), points=lambda n: n[2])
