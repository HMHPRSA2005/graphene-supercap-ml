"""Các đồ thị Matplotlib nhúng trong Qt, vẽ trên luồng giao diện."""
from __future__ import annotations

from pathlib import Path
from textwrap import wrap
from typing import TYPE_CHECKING

from PySide6.QtWidgets import QSizePolicy
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
import numpy as np

from app.dich_vu import CAU_GIOI_HAN

if TYPE_CHECKING:
    import pandas as pd
    from app.dich_vu import KetQuaDuDoan


_MAU_DU_DOAN = "#176f94"
_MAU_NGOAI_SUY = "#c75b58"
_MAU_DO = "#252f35"


def _nhan_ratio(ratio: float) -> str:
    return f"r = {ratio:g}".replace(".", ",")


def _duong_hop_le(bang, *cac_cot):
    """Giữ NaN ở điểm lỗi để không nối đường qua đoạn không hợp lệ."""
    a = bang[list(cac_cot)].to_numpy(dtype=float)
    hop_le = (np.isfinite(a) & (a > 0)).all(axis=1)
    if "khong_hop_le" in bang:
        hop_le &= ~bang["khong_hop_le"].to_numpy(dtype=bool)
    return np.where(hop_le[:, None], a, np.nan).T


def _bien_95(ax, bang, truc, cot, *, ngang=False):
    lo, hi = f"{cot}_L95", f"{cot}_U95"
    if lo not in bang or hi not in bang:
        return
    a, b = bang[lo].to_numpy(float), bang[hi].to_numpy(float)
    hop_le = np.isfinite(truc) & np.isfinite(a) & np.isfinite(b) & (a > 0) & (b >= a)
    if not hop_le.any():
        return
    bien = f"Biên {cot} 95%"
    if cot == "Csp":
        ve = ax.fill_between
    elif ngang:
        ve = ax.fill_betweenx
        bien += " tại Ed trung vị"
    else:
        ve = ax.fill_between
        bien += " tại Pd trung vị"
    ve(truc, a, b, where=hop_le, color=_MAU_DU_DOAN, alpha=0.14 if ngang else 0.24,
       label=bien, linewidth=0)
    # Một mức hợp lệ đứng riêng không tạo thành dải; vẫn hiện khoảng ở mức đó.
    rieng = hop_le & ~np.r_[False, hop_le[:-1]] & ~np.r_[hop_le[1:], False]
    if rieng.any():
        doan = ax.hlines if ngang else ax.vlines
        doan(truc[rieng], a[rieng], b[rieng], color=_MAU_DU_DOAN, alpha=0.45, linewidth=2)


class BieuDo(FigureCanvasQTAgg):
    """Một canvas co giãn; số đo đầy đủ được nạp một lần khi ứng dụng mở."""

    def __init__(self, thong_bao: str = "Chưa có kết quả để vẽ."):
        self.hinh = Figure(figsize=(6, 3), layout="constrained", facecolor="white")
        super().__init__(self.hinh)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(255, 160)
        self.so_lieu_do: pd.DataFrame | None = None
        self.ten_mo_hinh = ""
        self._thong_bao = thong_bao
        self.xoa()

    def xoa(self):
        self.ten_mo_hinh = ""
        self.hinh.clear()
        ax = self.hinh.add_subplot()
        ax.set_axis_off()
        ax.text(0.5, 0.5, self._thong_bao, ha="center", va="center", color="#56656f",
                fontsize=10, transform=ax.transAxes)
        self.draw_idle()

    def _tao_truc(self, *, xlabel, ylabel, title, xscale="linear", yscale="linear"):
        self.hinh.clear()
        ax = self.hinh.add_subplot()
        ax.set(xlabel=xlabel, ylabel=ylabel, title=title, xscale=xscale, yscale=yscale)
        ax.tick_params(labelsize=8)
        ax.title.set_fontsize(11)
        ax.xaxis.label.set_fontsize(9)
        ax.yaxis.label.set_fontsize(9)
        ax.grid(True, which="major", alpha=0.2)
        ax.set_axisbelow(True)
        return ax

    def _diem_do(self, kq: KetQuaDuDoan, x: str, y: str):
        if self.so_lieu_do is not None:
            do = self.so_lieu_do.loc[self.so_lieu_do["ratio"] == kq.dien_cuc.ratio]
            return _duong_hop_le(do, x, y)
        cot_do = f"{x}_do" if f"{x}_do" in kq.bang else x
        return _duong_hop_le(kq.bang[[cot_do, f"{y}_do"]], cot_do, f"{y}_do")

    def ve_csp_J(self, kq: KetQuaDuDoan):
        self.ten_mo_hinh = kq.mo_hinh.ten_hien_thi
        dien_cuc = kq.dien_cuc
        ax = self._tao_truc(xlabel="J (A/g)", ylabel="Csp (F/g)",
                           title=f"Điện dung riêng · {_nhan_ratio(dien_cuc.ratio)}", xscale="log")
        j, csp = _duong_hop_le(kq.bang, "J", "Csp")
        ax.plot(j, csp, color=_MAU_DU_DOAN, linewidth=1.7, marker="." if len(j) < 20 else None,
                label="Dự đoán")
        _bien_95(ax, kq.bang, j, "Csp")
        ax.scatter(*self._diem_do(kq, "J", "Csp"), marker="x", s=30, color=_MAU_DO,
                   label="Số đo thật", zorder=4)
        trai, phai = ax.get_xlim()
        ax.set_xlim(trai, phai)
        da_gan_nhan = False
        for a, b in ((trai, dien_cuc.J_min), (dien_cuc.J_max, phai)):
            if a < b:
                ax.axvspan(a, b, color=_MAU_NGOAI_SUY, alpha=0.14, zorder=0,
                           label=None if da_gan_nhan else "Ngoài miền đo")
                da_gan_nhan = True
        ax.legend(fontsize=8, loc="best", framealpha=0.9)
        self.draw_idle()

    def ve_ragone(self, kq: KetQuaDuDoan):
        self.ten_mo_hinh = kq.mo_hinh.ten_hien_thi
        ax = self._tao_truc(xlabel="Pd (W/kg)", ylabel="Ed (Wh/kg)", xscale="log", yscale="log",
                           title=f"Ragone · {_nhan_ratio(kq.dien_cuc.ratio)}")
        pd_, ed = _duong_hop_le(kq.bang, "Pd", "Ed")
        ax.plot(pd_, ed, color=_MAU_DU_DOAN, linewidth=1.7, marker="." if len(pd_) < 20 else None,
                label="Dự đoán")
        _bien_95(ax, kq.bang, pd_, "Ed")
        _bien_95(ax, kq.bang, ed, "Pd", ngang=True)
        ax.scatter(*self._diem_do(kq, "Pd", "Ed"), marker="x", s=30, color=_MAU_DO,
                   label="Số đo thật", zorder=4)
        ngoai = kq.bang["vi_tri"].eq("NGOẠI SUY").to_numpy() & np.isfinite(pd_) & np.isfinite(ed)
        if ngoai.any():
            ax.scatter(pd_[ngoai], ed[ngoai], marker="D", s=35, color=_MAU_NGOAI_SUY,
                       label="Ngoại suy (ngoài miền đo)", zorder=5)
        ax.legend(fontsize=8, loc="best", framealpha=0.9)
        self.draw_idle()

    def ve_ragone_8(self, duong: dict[float, pd.DataFrame], so_lieu_do: pd.DataFrame):
        ax = self._tao_truc(xlabel="Pd (W/kg)", ylabel="Ed (Wh/kg)", xscale="log", yscale="log",
                           title="Ragone của 8 điện cực trong miền đo")
        for ratio, bang in sorted(duong.items()):
            (net,) = ax.plot(*_duong_hop_le(bang, "Pd", "Ed"), label=_nhan_ratio(ratio), linewidth=1.4)
            do = so_lieu_do.loc[so_lieu_do["ratio"] == ratio]
            ax.scatter(*_duong_hop_le(do, "Pd", "Ed"), marker="x", s=18,
                       color=net.get_color(), zorder=4)
        ax.scatter([], [], marker="x", s=18, color=_MAU_DO, label="Số đo thật")
        xlim, ylim = ax.get_xlim(), ax.get_ylim()
        for dt in (1, 10, 100):
            # Chỉ vẽ đoạn nằm trong khung đã xác định bằng dữ liệu.
            trai = max(xlim[0], ylim[0] * 3600 / dt)
            phai = min(xlim[1], ylim[1] * 3600 / dt)
            if trai < phai:
                ax.plot([trai, phai], [trai * dt / 3600, phai * dt / 3600],
                        color="#68747a", linestyle="--", linewidth=0.8, zorder=1)
                x = trai * (phai / trai) ** 0.22
                ax.annotate(f"{dt} s", (x, x * dt / 3600), xytext=(1, 2),
                            textcoords="offset points", fontsize=7, color="#47555c", clip_on=True,
                            bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none", "pad": 1.0})
        ax.set(xlim=xlim, ylim=ylim)
        ax.legend(fontsize=7, ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.20),
                  columnspacing=0.9, frameon=False)
        self.draw_idle()

    def ve_cot_csp(self, bang_so_sanh: pd.DataFrame):
        ax = self._tao_truc(xlabel="Điện cực (tỉ lệ r)", ylabel="Csp (F/g)",
                           title="Điện dung riêng tại cùng mật độ dòng")
        (csp,) = _duong_hop_le(bang_so_sanh, "Csp")
        x = np.arange(len(csp))
        hop_le = np.isfinite(csp)
        ngoai = bang_so_sanh["vi_tri"].eq("NGOẠI SUY").to_numpy()
        for chon, mau, nhan in ((hop_le & ~ngoai, _MAU_DU_DOAN, "Trong miền đo"),
                                (hop_le & ngoai, _MAU_NGOAI_SUY, "Ngoại suy")):
            if chon.any():
                ax.bar(x[chon], csp[chon], color=mau, width=0.64, label=nhan)
        ax.set_xticks(x, [_nhan_ratio(r) for r in bang_so_sanh["ratio"]])
        ax.grid(False, axis="x")
        if hop_le.any():
            ax.set_ylim(0, float(np.nanmax(csp)) * 1.18)
            ax.legend(fontsize=8, loc="best", framealpha=0.9)
        self.draw_idle()

    def luu_png(self, path: str | Path):
        """Lưu PNG cỡ cố định kèm tên mô hình và giới hạn sử dụng, không đổi canvas màn hình."""
        co_chu = 7
        rong_cu, cao_cu = self.hinh.get_size_inches()
        rong, cao = 9.0, 5.5
        bo_cuc = self.hinh.get_layout_engine()
        rect = bo_cuc.get()["rect"]
        chan = None
        self.hinh.set_size_inches(rong, cao, forward=False)
        try:
            so_ky_tu = max(24, int((rong * 72 - 12) / (co_chu * 0.55)))
            noi_dung = (f"Mô hình: {self.ten_mo_hinh or 'chưa chọn'}", *CAU_GIOI_HAN)
            cac_dong = [dong for cau in noi_dung for dong in wrap(cau, width=so_ky_tu)]
            le = (len(cac_dong) * co_chu * 1.25 + 8) / (cao * 72)
            chan = self.hinh.text(0.5, 4 / (cao * 72), "\n".join(cac_dong),
                                  ha="center", va="bottom", fontsize=co_chu, color="#47555c")
            bo_cuc.set(rect=(0, le, 1, 1 - le))
            self.hinh.savefig(path, dpi=160, format="png")
        finally:
            if chan is not None:
                chan.remove()
            bo_cuc.set(rect=rect)
            self.hinh.set_size_inches(rong_cu, cao_cu, forward=False)
            self.draw_idle()
