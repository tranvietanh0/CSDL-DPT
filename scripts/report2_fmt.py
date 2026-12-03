"""Dinh dang so cho Bao cao 2 theo quy uoc tieng Viet: dau phay thap phan (0,346), danh sach so ngan cach bang ';'."""
from __future__ import annotations


def vn(x: float, nd: int = 3) -> str:
    """So thuc voi nd chu so thap phan, dau phay: vn(0.3456) -> '0,346'."""
    return f"{x:.{nd}f}".replace(".", ",")


def f3(x: float) -> str:
    return vn(x, 3)


def pct(x: float, nd: int = 1) -> str:
    """Ti le -> phan tram: pct(0.9053) -> '90,5%'."""
    return f"{vn(100 * x, nd)}%"


def nums(values, nd: int = 3) -> str:
    """Danh sach so: '0,123; 0,456; …' (dau ';' de khong lan voi dau phay thap phan)."""
    return "; ".join(vn(float(v), nd) for v in values)
