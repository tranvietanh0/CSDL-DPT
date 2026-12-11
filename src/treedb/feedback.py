"""Điều chỉnh vector truy vấn theo phản hồi liên quan bằng Rocchio.

Kéo vector về trung bình các ảnh được đánh dấu liên quan và đẩy ra xa các ảnh không liên quan.
Cắt các ô biểu đồ âm về 0 và chuẩn hóa lại các khối được chỉ định trước khi xếp hạng lại.
"""
from __future__ import annotations

import numpy as np

# Hệ số lần lượt dùng cho truy vấn gốc, nhóm liên quan và nhóm không liên quan.
ALPHA, BETA, GAMMA = 1.0, 0.75, 0.25


def rocchio(q: np.ndarray, relevant: np.ndarray | None, nonrelevant: np.ndarray | None,
            alpha: float = ALPHA, beta: float = BETA, gamma: float = GAMMA) -> np.ndarray:
    """Tạo vector truy vấn mới từ q và các ma trận ảnh phản hồi có sẵn.

    Chia cho tổng hệ số thực sự tham gia để giữ thang đo của vector khi dùng các khoảng cách như L2.
    """
    # Chỉ thêm hoặc trừ hệ số của nhóm có ảnh.
    out, total = alpha * q.astype(np.float64), alpha
    if relevant is not None and len(relevant):
        out += beta * relevant.mean(axis=0)
        total += beta
    if nonrelevant is not None and len(nonrelevant):
        out -= gamma * nonrelevant.mean(axis=0)
        total -= gamma
    return (out / total).astype(np.float32)


def renormalize_histograms(v: np.ndarray, layout: list[tuple[str, int]], hist_blocks: set[str]) -> np.ndarray:
    """Cắt giá trị âm rồi chuẩn hóa L1 cho các khối biểu đồ được chỉ định."""
    v = v.copy()
    i = 0
    for name, d in layout:
        if name in hist_blocks:
            blk = np.clip(v[i:i + d], 0, None)
            s = blk.sum()
            v[i:i + d] = blk / s if s > 0 else blk
        i += d
    return v


def apply_feedback(space, feats: dict[str, np.ndarray], relevant_ids: list[int], nonrelevant_ids: list[int],
                   hist_blocks: set[str]) -> dict[str, np.ndarray]:
    """Dùng vector của những ảnh được đánh dấu để cập nhật từng bộ đặc trưng của truy vấn."""
    # Đổi mã ảnh thành vị trí trong ma trận trước khi lấy các nhóm liên quan và không liên quan.
    rel = [space.pos[int(i)] for i in relevant_ids if int(i) in space.pos]
    non = [space.pos[int(i)] for i in nonrelevant_ids if int(i) in space.pos]
    out = {}
    for s, q in feats.items():
        X = space.X[s]
        v = rocchio(q, X[rel] if rel else None, X[non] if non else None)
        if space.metric[s] == "l1":
            v = renormalize_histograms(v, space.layout[s], hist_blocks)
        out[s] = v
    return out
