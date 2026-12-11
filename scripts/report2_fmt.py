"""Định dạng số trong Báo cáo 2 theo quy ước tiếng Việt."""
# Dùng dấu phẩy cho phần thập phân theo định dạng chung của báo cáo.
from __future__ import annotations


def vn(x: float, nd: int = 3) -> str:
    """Định dạng số thực với nd chữ số thập phân và dùng dấu phẩy."""
    return f"{x:.{nd}f}".replace(".", ",")


def f3(x: float) -> str:
    return vn(x, 3)


def pct(x: float, nd: int = 1) -> str:
    """Đổi tỷ lệ thành chuỗi phần trăm."""
    return f"{vn(100 * x, nd)}%"


def nums(values, nd: int = 3) -> str:
    """Ngăn cách các số bằng dấu chấm phẩy để phân biệt với dấu phẩy thập phân."""
    return "; ".join(vn(float(v), nd) for v in values)
