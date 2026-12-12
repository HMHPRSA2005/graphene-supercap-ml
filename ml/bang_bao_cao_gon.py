"""Bảng gọn cho báo cáo 4 mô hình (chạy sau ml.luu_best, trước ml.dong_goi).

Đọc `best/diem_cau_hinh.csv` (điểm mỗi cấu hình × KB, trung bình qua 10 hạt giống) và ghi vào `bang_ch5/`:
- `bang_4_mo_hinh`: 4 mô hình ở cấu hình tốt nhất của từng mô hình (theo điểm tổng hợp) + đối chứng.
- `bang_cac_lan_chay`: điểm theo phương án dữ liệu A/B/C/D (×100, σ 3%) của từng mô hình, KB1/KB2/tổng hợp.
- `bang_bien_the_c`: điểm tổng hợp của phương án C theo hệ số sinh mẫu và sai số lặp.

    python -X utf8 -m ml.bang_bao_cao_gon --thu-muc ket_qua/giai_doan_1_gon
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .rut_gon import DOI_CHUNG, MO_HINH_GON
from .ve_hinh_ch5 import DauRa

TEN = {"svr": "SVR", "gp_da_nhiem": "GP đa nhiệm", "mlp": "MLP", "gpr": "GPR", "chon_dang_ham": "Đối chứng"}
KHOA = ["mo_hinh", "cach", "n_ao", "sigma_lap"]


def _so(v):
    return "—" if not np.isfinite(v) else f"{v:.2f}".replace(".", ",")


def _o(tb, sd):
    if not np.isfinite(tb):
        return "—"
    return _so(tb) if not np.isfinite(sd) or sd < 0.005 else f"{_so(tb)} ± {_so(sd)}"


def _nhan_cau_hinh(cach, n_ao, sigma):
    if cach == "A":
        return "A"
    s = f"{cach} ×{int(n_ao)}"
    return s + (f", σ {100*sigma:g}%" if cach == "C" else "")


def bang_tong(diem):
    """Một hàng/cấu hình: điểm KB1, KB2 và tổng hợp (chỉ cấu hình có đủ cả hai KB)."""
    r = diem.pivot_table(index=KHOA, columns="kb",
                         values=["diem", "MAPE_Csp", "MAPE_Csp_sd", "MAPE_Pd", "MAPE_Pd_sd"], aggfunc="first")
    r.columns = [f"{a}_{b}" for a, b in r.columns]
    r = r.dropna(subset=["diem_KB1", "diem_KB2"]).reset_index()
    r["tong"] = (r.diem_KB1 + r.diem_KB2) / 2
    return r


def bang_4_mo_hinh(tong, out):
    hang = []
    for mh in (*MO_HINH_GON, "chon_dang_ham"):
        g = tong.loc[tong.mo_hinh == mh].sort_values("tong")
        if g.empty:
            continue
        t = g.iloc[0]
        nhan = "Chọn dạng hàm" if mh in DOI_CHUNG else _nhan_cau_hinh(t.cach, t.n_ao, t.sigma_lap)
        hang.append({"mo_hinh": TEN[mh], "cau_hinh": nhan,
                     "KB1_Csp": _o(t.MAPE_Csp_KB1, t.MAPE_Csp_sd_KB1), "KB1_Pd": _o(t.MAPE_Pd_KB1, t.MAPE_Pd_sd_KB1),
                     "KB2_Csp": _o(t.MAPE_Csp_KB2, t.MAPE_Csp_sd_KB2), "KB2_Pd": _o(t.MAPE_Pd_KB2, t.MAPE_Pd_sd_KB2),
                     "tong": _so(t.tong)})
    out.luu_tabular(pd.DataFrame(hang), "bang_4_mo_hinh",
                    "MAPE (%), trung bình điện cực rồi trung bình ± SD qua 10 hạt giống (không ghi SD với mô hình tất định). "
                    "Điểm = trung bình của (MAPE Csp + MAPE Pd)/2 trên KB1 và KB2. Mỗi mô hình lấy cấu hình có điểm thấp nhất; "
                    "A chỉ dùng số đo thật; đối chứng khớp trực tiếp trên số đo thật.",
                    {"mo_hinh": "Mô hình", "cau_hinh": "Cấu hình", "KB1_Csp": r"KB1 $C_{sp}$",
                     "KB1_Pd": r"KB1 $P_d$", "KB2_Csp": r"KB2 $C_{sp}$", "KB2_Pd": r"KB2 $P_d$", "tong": "Điểm"},
                    [0.12, 0.14, 0.155, 0.155, 0.17, 0.155, 0.08])


def bang_cac_lan_chay(tong, out):
    chuan = tong.loc[(tong.cach == "A") | ((tong.n_ao == 100) & np.isclose(tong.sigma_lap, 0.03))]
    hang = []
    for mh in MO_HINH_GON:
        g = chuan.loc[chuan.mo_hinh == mh].set_index("cach")
        for nhan, cot in (("KB1", "diem_KB1"), ("KB2", "diem_KB2"), ("Tổng hợp", "tong")):
            r = {"mo_hinh": TEN[mh] if nhan == "KB1" else "", "muc": nhan}
            for c in "ABCD":
                r[c] = _so(g.loc[c, cot]) if c in g.index else "—"
            hang.append(r)
    out.luu_tabular(pd.DataFrame(hang), "bang_cac_lan_chay",
                    "Điểm (%) = (MAPE Csp + MAPE Pd)/2, trung bình qua 10 hạt giống; B, C, D ×100, σ lặp 3%; "
                    "GP đa nhiệm chỉ chạy phương án A. Thấp hơn là tốt hơn.",
                    {"mo_hinh": "Mô hình", "muc": "Kịch bản", "A": "A", "B": "B", "C": "C", "D": "D"},
                    [0.22, 0.18, 0.15, 0.15, 0.15, 0.15])


def bang_bien_the_c(tong, out):
    c = tong.loc[tong.cach == "C"]
    hang = []
    for mh in MO_HINH_GON:
        g = c.loc[c.mo_hinh == mh]
        if g.empty:
            continue
        r = {"mo_hinh": TEN[mh]}
        for n in (10, 100, 1000, 10000):
            e = g.loc[(g.n_ao == n) & np.isclose(g.sigma_lap, 0.03)]
            r[f"n{n}"] = _so(e.tong.iloc[0]) if not e.empty else "—"
        for s in (0.01, 0.05, 0.10):
            e = g.loc[(g.n_ao == 100) & np.isclose(g.sigma_lap, s)]
            r[f"s{int(round(100*s))}"] = _so(e.tong.iloc[0]) if not e.empty else "—"
        hang.append(r)
    out.luu_tabular(pd.DataFrame(hang), "bang_bien_the_c",
                    "Điểm tổng hợp (%) của phương án C. Bốn cột đầu: hệ số sinh mẫu với σ lặp 3%; "
                    "ba cột sau: sai số lặp giả định với ×100 (σ 3% chính là cột ×100).",
                    {"mo_hinh": "Mô hình", "n10": r"$\times10$", "n100": r"$\times100$", "n1000": r"$\times1000$",
                     "n10000": r"$\times10^4$", "s1": r"σ 1\%", "s5": r"σ 5\%", "s10": r"σ 10\%"},
                    [0.16, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--thu-muc", type=Path, default=Path("ket_qua/giai_doan_1_gon"))
    a = p.parse_args(argv)
    diem = pd.read_csv(a.thu_muc / "best" / "diem_cau_hinh.csv")
    diem = diem.loc[diem.mo_hinh.isin([*MO_HINH_GON, *DOI_CHUNG]) & ~diem.khong_hop_le.astype(bool)]
    tong = bang_tong(diem)
    out = DauRa(a.thu_muc)
    bang_4_mo_hinh(tong, out)
    bang_cac_lan_chay(tong, out)
    bang_bien_the_c(tong, out)
    for t in out.tep:
        print(f"Đã ghi {t}")


if __name__ == "__main__":
    main()
