"""Dịch vụ dự đoán và xuất bảng của GCD-Predict, không phụ thuộc Qt."""
from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager, redirect_stdout
from dataclasses import dataclass
from datetime import datetime
from io import StringIO
import json
import os
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd

from ml import vat_ly, vung_ung_dung
from ml.du_doan import _dien_cuc, de_xuat_muc_do, du_doan_luoi
from ml.du_lieu import doc_so_lieu
from ml.luu_best import tai_best

KHOA_MO_HINH = ("chung", "co_khoang", "KB1", "KB2")
# Ứng dụng tự chọn mô hình theo tính năng, người dùng không phải chọn:
# - giá trị dự đoán, so sánh điện cực, Ragone, chọn theo ứng dụng: best_chung (điểm tổng hợp tốt nhất);
# - khoảng 95% và đề xuất mức đo tiếp theo: best_co_khoang (mô hình có khoảng dự đoán được chọn).
KHOA_DU_DOAN = "chung"
KHOA_KHOANG = "co_khoang"
TINH_NANG_MO_HINH: tuple[tuple[str, str], ...] = (
    ("Dự đoán Csp, V̄, Ed, Pd, Δt", KHOA_DU_DOAN),
    ("Khoảng 95% và đề xuất mức đo tiếp theo", KHOA_KHOANG),
    ("So sánh 8 điện cực", KHOA_DU_DOAN),
    ("Đường cong Ragone", KHOA_DU_DOAN),
    ("Chọn theo ứng dụng", KHOA_DU_DOAN),
)
CAU_GIOI_HAN: tuple[str, ...] = (
    "Khớp lại trên toàn bộ 48 số đo để sử dụng, không phải kết quả kiểm tra.",
    "Giá trị vật liệu điện cực trong hệ ba điện cực, chuẩn hóa theo khối lượng hoạt chất; không phải thiết bị đóng gói.",
)

# Tên hiển thị cho các mã mô hình; mã không có trong bảng được hiện nguyên văn.
TEN_MO_HINH_GON: dict[str, str] = {
    "gpr": "GPR", "svr": "SVR", "mlp": "MLP", "ridge": "Ridge", "rf": "RF", "gb": "GB",
    "gpr_lai": "GPR lai vật lý", "gp_da_nhiem": "GP đa nhiệm", "tabpfn": "TabPFN v2", "tabm": "TabM",
}

_DAI_LUONG = ("Csp", "Vbar", "Ed", "Pd", "dt")
_DON_VI = {"J": "A/g", "Csp": "F/g", "Vbar": "V", "Ed": "Wh/kg", "Pd": "W/kg", "dt": "s"}
_KY_HIEU = {"Vbar": "V̄", "dt": "Δt"}
_COT_DO = ["ratio", "I_mA", "J", *_DAI_LUONG]
_COT_KHOANG = [f"{c}_{b}" for c in _DAI_LUONG[:-1] for b in ("L95", "U95")]
_COT_THAT = ("Csp", "Ed", "Pd")
_MO_TA_MO_HINH = {
    "chung": "Mô hình khuyên dùng để cân bằng sai số nội suy và ngoại suy",
    "co_khoang": "Dùng khi cần khoảng dự đoán 95% và đề xuất mức đo tiếp theo",
    "KB1": "Ưu tiên dự đoán mức dòng chưa đo nhưng nằm trong miền đo",
    "KB2": "Tối ưu theo bài kiểm tra ngoại suy, vẫn cần xác nhận bằng phép đo",
}
TEN_COT: dict[str, str] = {
    "ratio": "Tỉ lệ r",
    "I_mA": "I (mA)",
    "dong_mA": "I (mA)",
    "vi_tri": "Vị trí",
    **{c: f"{_KY_HIEU.get(c, c)} ({d})" for c, d in _DON_VI.items()},
    **{f"{c}_{b}": f"{_KY_HIEU.get(c, c)} {ten} 95% ({_DON_VI[c]})"
       for c in _DAI_LUONG[:-1] for b, ten in (("L95", "thấp"), ("U95", "cao"))},
    **{f"{c}_do": f"{c} đã đo ({_DON_VI[c]})" for c in _COT_THAT},
    "khong_hop_le": "Không hợp lệ",
    "hang_Csp": "Hạng Csp",
    "hang_Pd": "Hạng Pd",
    "vung": "Vùng",
    **{f"Ed_{p:g}": f"Ed (Wh/kg) tại Pd = {p:g} kW/kg" for p in vung_ung_dung.MOC_PD_KW},
    "logCsp_sd": "σ_logCsp",
    "khoi_luong_g": "Khối lượng (g)",
    "ly_do": "Lý do",
}


def thu_muc_best_mac_dinh() -> Path:
    if thu_muc := os.environ.get("GCD_BEST_DIR"):
        return Path(thu_muc).expanduser()
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent / "mo_hinh"
    return Path(__file__).resolve().parents[1] / "ket_qua" / "giai_doan_2_gon" / "best"


@dataclass(frozen=True)
class DienCuc:
    ratio: float
    khoi_luong_mg: float
    J_min: float
    J_max: float
    I_do_mA: tuple[float, ...]
    nhan: str


@dataclass(frozen=True)
class ThongTinMoHinh:
    khoa: str
    ten_hien_thi: str
    mo_hinh: str
    cach: str
    n_ao: int
    sigma_lap: float
    tham_so: str
    mape: dict[str, dict[str, float]]
    ho_tro_khoang: bool
    mo_ta: str


@dataclass
class KetQuaDuDoan:
    dien_cuc: DienCuc
    mo_hinh: ThongTinMoHinh
    bang: pd.DataFrame
    de_xuat: dict
    canh_bao: list[str]
    # Khi dự đoán tự động: bảng đầy đủ của mô hình có khoảng (cùng thứ tự J) và thông tin của nó.
    bang_khoang: pd.DataFrame | None = None
    mo_hinh_khoang: ThongTinMoHinh | None = None


def _so_viet(v: float, dinh_dang: str = "g") -> str:
    return format(v, dinh_dang).replace(".", ",")


def _thong_tin_mo_hinh(khoa: str, thong_tin: dict) -> ThongTinMoHinh:
    cfg = thong_tin["cau_hinh"]
    ten = cfg["mo_hinh"]
    ten_gon = TEN_MO_HINH_GON.get(ten, ten)
    nhan = {
        "chung": f"Khuyên dùng — {ten_gon}",
        "co_khoang": f"Có khoảng tin cậy 95% — {ten_gon}",
        "KB1": "Tối ưu nội suy",
        "KB2": "Tối ưu ngoại suy",
    }
    mape = {kb: {c: float(diem[f"MAPE_{c}"]) for c in ("Csp", "Pd")}
            for kb, diem in thong_tin["chi_tiet_kb"].items()}
    sai_so = "; ".join(
        f"{kb} ({loai}): " + (", ".join(f"{c} {_so_viet(v, '.1f')}%" for c, v in mape[kb].items())
                             if kb in mape else "không có số liệu")
        for kb, loai in (("KB1", "nội suy"), ("KB2", "ngoại suy"))
    )
    return ThongTinMoHinh(khoa, f"{nhan[khoa]} (best_{khoa})", ten, cfg["cach"], int(cfg["n_ao"]),
                         float(cfg["sigma_lap"]), cfg["tham_so"], mape, bool(thong_tin["ho_tro_khoang"]),
                         f"{_MO_TA_MO_HINH[khoa]}. MAPE kiểm tra {sai_so}.")


def _so_duong(gia_tri, ten: str) -> float:
    try:
        so = float(gia_tri)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{ten} phải là số hữu hạn và lớn hơn 0.") from exc
    if not np.isfinite(so) or so <= 0:
        raise ValueError(f"{ten} phải là số hữu hạn và lớn hơn 0.")
    return so


def _bang_du_doan(mo_hinh, dc: DienCuc, g: pd.DataFrame, j: np.ndarray) -> pd.DataFrame:
    bang = du_doan_luoi(mo_hinh, dc.ratio, j)
    j = bang.J.to_numpy()
    trung = np.isclose(j[:, None], g.J.to_numpy()[None, :], rtol=1e-8, atol=1e-10)
    da_do = trung.any(axis=1)
    trong_mien = (j >= dc.J_min) & (j <= dc.J_max)
    bang["vi_tri"] = np.select([da_do, trong_mien], ["đã đo", "nội suy"], default="NGOẠI SUY")
    bang["I_mA"] = j * dc.khoi_luong_mg
    for c in _COT_THAT:
        bang[f"{c}_do"] = np.where(da_do, g[c].to_numpy()[trung.argmax(axis=1)], np.nan)
    gia_tri = bang[["I_mA", *_DAI_LUONG]].to_numpy()
    bang["khong_hop_le"] |= ~np.all(np.isfinite(gia_tri) & (gia_tri > 0), axis=1)
    return bang


def _canh_bao_du_doan(bang: pd.DataFrame, tt: ThongTinMoHinh) -> list[str]:
    canh_bao = []
    if n := int(bang.vi_tri.eq("NGOẠI SUY").sum()):
        diem = tt.mape.get("KB2")
        mape = ("; ".join(f"{c} = {_so_viet(v, '.1f')}%" for c, v in diem.items())
                if diem else "không có số liệu cho mô hình này")
        canh_bao.append(f"NGOẠI SUY: {n}/{len(bang)} hàng ngoài miền đo. MAPE kiểm tra KB2: {mape}. "
                         "Cần xác nhận bằng phép đo trước khi sử dụng.")
        if any(c.endswith("_L95") for c in bang):
            canh_bao.append(f"Khoảng 95% ở hàng NGOẠI SUY là khoảng dự đoán của mô hình "
                            f"{TEN_MO_HINH_GON.get(tt.mo_hinh, tt.mo_hinh)}, chưa được kiểm chứng ngoài miền đo.")
    if n := int(bang.khong_hop_le.sum()):
        canh_bao.append(f"Có {n}/{len(bang)} dự đoán không hợp lệ do giá trị không hữu hạn hoặc không dương.")
    return canh_bao


_JITTER_VI = ("Ma trận hiệp phương sai của GP gần suy biến nên thư viện đã cộng thêm một lượng nhiễu số rất nhỏ "
               "vào đường chéo (thông báo kỹ thuật, không phải lỗi).")


def _thong_diep(ghi: list[warnings.WarningMessage]) -> list[str]:
    # Bỏ cảnh báo nhắc nâng cấp/ghi chú nội bộ của torch: không liên quan đến độ tin cậy của kết quả.
    thong_diep = [str(w.message) for w in ghi
                  if not issubclass(w.category, (DeprecationWarning, FutureWarning))
                  and "deprecated" not in str(w.message).lower()
                  and not str(w.message).startswith("Sparse invariant checks")]
    return [_JITTER_VI if s.startswith("A not p.d., added jitter") else s for s in thong_diep]


def _doi_ten_cot(bang: pd.DataFrame) -> pd.DataFrame:
    return bang.rename(columns=TEN_COT | bang.attrs.get("ten_cot", {}))


def _canh_bao_ragone(cac_bang: dict[float, pd.DataFrame]) -> list[str]:
    return list(dict.fromkeys(canh_bao for bang in cac_bang.values() for canh_bao in bang.attrs["canh_bao"]))


@contextmanager
def _ghi_tep(duong_dan: Path):
    try:
        duong_dan.parent.mkdir(parents=True, exist_ok=True)
        yield
    except OSError as exc:
        raise ValueError(
            f"Không ghi được {duong_dan.name}: tệp đang mở trong chương trình khác hoặc không có quyền ghi. "
            "Đóng tệp rồi thử lại."
        ) from exc


class DichVu:
    def __init__(self, thu_muc_best: Path | None = None):
        self.thu_muc_best = thu_muc_best_mac_dinh() if thu_muc_best is None else Path(thu_muc_best)
        # Best TabPFN cần checkpoint v2; bản đóng gói đặt nó cạnh best_*.joblib để chạy không cần mạng.
        ckpt = self.thu_muc_best / "tabpfn-v2-regressor.ckpt"
        if ckpt.is_file():
            os.environ.setdefault("GCD_TABPFN_CKPT", str(ckpt))
        self.loi_mo_hinh: list[str] = []
        self._so_lieu = doc_so_lieu()
        self._so_lieu["dt"] = vat_ly.dt_xa(self._so_lieu.Ed, self._so_lieu.Pd)
        self._dien_cuc: dict[float, DienCuc] = {}
        for ratio in self._so_lieu.ratio.unique():
            g = _dien_cuc(self._so_lieu, ratio)
            j_min, j_max = float(g.J.iloc[0]), float(g.J.iloc[-1])
            khoi_luong_mg = 10.0 / j_min
            i_do = g.J.to_numpy() * khoi_luong_mg
            self._so_lieu.loc[g.index, "I_mA"] = i_do
            nhan = f"r = {_so_viet(ratio)}  (m = {_so_viet(khoi_luong_mg, '.2f')} mg)"
            self._dien_cuc[ratio] = DienCuc(float(ratio), khoi_luong_mg, j_min, j_max, tuple(i_do), nhan)
        self._best: dict[str, tuple[object, ThongTinMoHinh]] = {}
        self._ragone: dict[str, dict[float, pd.DataFrame]] = {}

    def danh_sach_dien_cuc(self) -> list[DienCuc]:
        return list(self._dien_cuc.values())

    def so_lieu_do(self) -> pd.DataFrame:
        return self._so_lieu.loc[:, _COT_DO].copy()

    def _tep_best(self, khoa: str) -> Path:
        return self.thu_muc_best / f"best_{khoa}.joblib"

    def danh_sach_mo_hinh(self) -> list[ThongTinMoHinh]:
        ket_qua = []
        loi = self.loi_mo_hinh
        loi.clear()
        for khoa in KHOA_MO_HINH:
            tep = self._tep_best(khoa)
            ben_canh = tep.with_suffix(".json")
            if tep.is_file() and ben_canh.is_file():
                try:
                    ket_qua.append(_thong_tin_mo_hinh(khoa, json.loads(ben_canh.read_text(encoding="utf-8"))))
                except (json.JSONDecodeError, UnicodeError):
                    loi.append(f"Tệp {ben_canh.name} không chứa JSON UTF-8 hợp lệ.")
                except KeyError as exc:
                    loi.append(f"Tệp {ben_canh.name} thiếu khóa bắt buộc {exc}.")
                except (TypeError, ValueError, AttributeError, OverflowError):
                    loi.append(f"Tệp {ben_canh.name} có cấu hình mô hình không hợp lệ.")
                except OSError:
                    loi.append(f"Không đọc được tệp {ben_canh.name}.")
        return ket_qua

    def _nap(self, khoa: str) -> tuple[object, ThongTinMoHinh, list[str]]:
        if khoa not in KHOA_MO_HINH:
            raise ValueError(f"Mô hình {khoa!r} không được hỗ trợ; hãy chọn một mô hình trong danh sách.")
        if khoa in self._best:
            mo_hinh, tt = self._best[khoa]
            return mo_hinh, tt, []
        tep = self._tep_best(khoa)
        thieu = [p.name for p in (tep, tep.with_suffix(".json")) if not p.is_file()]
        if thieu:
            raise ValueError(f"Thiếu tệp mô hình {', '.join(thieu)} trong thư mục {self.thu_muc_best}.")
        chu = StringIO()
        with warnings.catch_warnings(record=True) as ghi, redirect_stdout(chu):
            warnings.simplefilter("always")
            mo_hinh, thong_tin = tai_best(tep)
        canh_bao = [s.strip() for s in chu.getvalue().splitlines() if s.strip()] + _thong_diep(ghi)
        tt = _thong_tin_mo_hinh(khoa, thong_tin)
        self._best[khoa] = mo_hinh, tt
        return mo_hinh, tt, canh_bao

    def _nhom_dien_cuc(self, ratio: float) -> tuple[DienCuc, pd.DataFrame]:
        g = _dien_cuc(self._so_lieu, _so_duong(ratio, "Tỉ lệ điện cực"))
        return self._dien_cuc[g.ratio.iloc[0]], g

    def du_doan(self, khoa: str, ratio: float, gia_tri: Sequence[float] | None,
                don_vi: str = "mA") -> KetQuaDuDoan:
        if don_vi not in ("mA", "A/g"):
            raise ValueError("Đơn vị dòng phải là mA hoặc A/g.")
        dc, g = self._nhom_dien_cuc(ratio)
        if gia_tri is None:
            j = np.unique(np.r_[np.geomspace(dc.J_min, dc.J_max, 100), g.J.to_numpy()])
        else:
            thong_bao = "Danh sách dòng điện/mật độ dòng không được rỗng và chỉ chứa số hữu hạn, lớn hơn 0."
            try:
                j = np.asarray(gia_tri, dtype=float)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(thong_bao) from exc
            if j.ndim != 1 or not j.size or not np.all(np.isfinite(j) & (j > 0)):
                raise ValueError(thong_bao)
            if don_vi == "mA":
                with np.errstate(over="ignore", under="ignore"):
                    j = j / dc.khoi_luong_mg
                if not np.all(np.isfinite(j) & (j > 0)):
                    raise ValueError("Dòng điện nằm ngoài phạm vi biểu diễn khi đổi sang A/g.")
            j = np.sort(j)
        mo_hinh, tt, canh_bao_nap = self._nap(khoa)
        with warnings.catch_warnings(record=True) as ghi:
            warnings.simplefilter("always")
            bang = _bang_du_doan(mo_hinh, dc, g, j)
            de_xuat = de_xuat_muc_do(mo_hinh, self._so_lieu, dc.ratio, np.arange(10, 201, 10))
        canh_bao = list(dict.fromkeys(canh_bao_nap + _thong_diep(ghi) + _canh_bao_du_doan(bang, tt)))
        cot = ["I_mA", "J", "vi_tri", *_DAI_LUONG, *(c for c in _COT_KHOANG if c in bang),
               *(f"{c}_do" for c in _COT_THAT), "khong_hop_le"]
        return KetQuaDuDoan(dc, tt, bang[cot], de_xuat, canh_bao)

    def du_doan_tu_dong(self, ratio: float, gia_tri: Sequence[float] | None,
                        don_vi: str = "mA") -> KetQuaDuDoan:
        """Giá trị từ best_chung; khoảng 95% của Csp và đề xuất đo tiếp từ best_co_khoang."""
        kq = self.du_doan(KHOA_DU_DOAN, ratio, gia_tri, don_vi)
        try:
            kq_k = self.du_doan(KHOA_KHOANG, ratio, gia_tri, don_vi)
        except ValueError as exc:
            kq.canh_bao.append(f"Không có khoảng 95% và đề xuất mức đo: {exc}")
            return kq
        bang = kq.bang.copy()
        sau_csp = bang.columns.get_loc("Csp") + 1
        for i, c in enumerate(c for c in ("Csp_L95", "Csp_U95") if c in kq_k.bang):
            bang.insert(sau_csp + i, c, kq_k.bang[c].to_numpy())
        # Cảnh báo ngoại suy đã có ở mô hình chính; giữ các lưu ý riêng của mô hình có khoảng.
        canh_bao = kq.canh_bao + [s for s in kq_k.canh_bao if not s.startswith("NGOẠI SUY:")]
        return KetQuaDuDoan(kq.dien_cuc, kq.mo_hinh, bang, kq_k.de_xuat, list(dict.fromkeys(canh_bao)),
                            kq_k.bang, kq_k.mo_hinh)

    def so_sanh_cung_J(self, khoa: str, J: float) -> pd.DataFrame:
        j = np.array([_so_duong(J, "Mật độ dòng J")])
        mo_hinh, tt, canh_bao_nap = self._nap(khoa)
        with warnings.catch_warnings(record=True) as ghi:
            warnings.simplefilter("always")
            bang = pd.concat([_bang_du_doan(mo_hinh, dc, _dien_cuc(self._so_lieu, dc.ratio), j)
                              for dc in self._dien_cuc.values()], ignore_index=True)
        xep_hang = ~bang.khong_hop_le & bang.vi_tri.ne("NGOẠI SUY")
        for c in ("Csp", "Pd"):
            bang[f"hang_{c}"] = bang[c].where(xep_hang).rank(method="min", ascending=False)
        canh_bao = canh_bao_nap + _thong_diep(ghi) + _canh_bao_du_doan(bang, tt)
        bang = bang[["ratio", "I_mA", "vi_tri", *_DAI_LUONG, "hang_Csp", "hang_Pd", "khong_hop_le"]]
        bang.attrs["canh_bao"] = list(dict.fromkeys(canh_bao))
        return bang

    def duong_ragone(self, khoa: str) -> dict[float, pd.DataFrame]:
        mo_hinh, _, canh_bao_nap = self._nap(khoa)
        if khoa not in self._ragone:
            cac_bang = {}
            for ratio in self._dien_cuc:
                with warnings.catch_warnings(record=True) as ghi:
                    warnings.simplefilter("always")
                    bang = vung_ung_dung.du_doan_mien_do(mo_hinh, self._so_lieu, ratio)
                bang.attrs["canh_bao"] = list(dict.fromkeys(_thong_diep(ghi)))
                cac_bang[ratio] = bang
            self._ragone[khoa] = cac_bang
        cac_bang = self._ragone[khoa]
        if not canh_bao_nap:
            return cac_bang
        # Giữ cảnh báo nạp lần đầu ở kết quả lần này, không lưu cùng lưới cache.
        ket_qua = {}
        for ratio, bang in cac_bang.items():
            bang_moi = bang.copy(deep=False)
            bang_moi.attrs["canh_bao"] = list(dict.fromkeys(canh_bao_nap + bang.attrs["canh_bao"]))
            ket_qua[ratio] = bang_moi
        return ket_qua

    def ed_cung_pd(self, khoa: str) -> pd.DataFrame:
        cac_bang = self.duong_ragone(khoa)
        bang = vung_ung_dung.bang_cung_pd(cac_bang)
        bang.attrs["canh_bao"] = _canh_bao_ragone(cac_bang)
        return bang

    def bang_vung(self, khoa: str, dt_moc=(10.0, 100.0)) -> pd.DataFrame:
        try:
            a, b = dt_moc
        except (TypeError, ValueError) as exc:
            raise ValueError("Cần hai mốc thời gian phân vùng.") from exc
        a, b = _so_duong(a, "Mốc thời gian thấp"), _so_duong(b, "Mốc thời gian cao")
        if a >= b:
            raise ValueError("Mốc thời gian thấp phải nhỏ hơn mốc thời gian cao.")
        cac_bang = self.duong_ragone(khoa)
        bang = vung_ung_dung.bang_vung(cac_bang, (a, b))
        bang.attrs["canh_bao"] = _canh_bao_ragone(cac_bang)
        # ML trả chuỗi khoảng Pd đã đổi từ W/kg sang kW/kg cho riêng bảng vùng.
        bang.attrs["ten_cot"] = {"Pd": "Pd (kW/kg)"}
        return bang

    def truy_van_ung_dung(self, khoa: str, *, dt_min=None, dt_max=None, pd_min=None, ed_min=None,
                          ratios: Sequence[float] | None = None) -> pd.DataFrame:
        if dt_min is not None:
            dt_min = _so_duong(dt_min, "Δt tối thiểu")
        if dt_max is not None:
            dt_max = _so_duong(dt_max, "Δt tối đa")
        if pd_min is not None:
            pd_min = _so_duong(pd_min, "Pd tối thiểu")
        if ed_min is not None:
            ed_min = _so_duong(ed_min, "Ed tối thiểu")
        if dt_min is not None and dt_max is not None and dt_min > dt_max:
            raise ValueError("Δt tối thiểu không được lớn hơn Δt tối đa.")
        if sum((dt_min is not None or dt_max is not None, pd_min is not None, ed_min is not None)) > 1:
            raise ValueError("Chỉ chọn một loại điều kiện: khoảng Δt, Pd tối thiểu hoặc Ed tối thiểu.")
        if ratios is None:
            chon = self._dien_cuc
        else:
            try:
                chon = sorted({self._nhom_dien_cuc(r)[0].ratio for r in ratios})
            except TypeError as exc:
                raise ValueError("Hãy chọn tỉ lệ điện cực từ danh sách.") from exc
            if not chon:
                raise ValueError("Hãy chọn ít nhất một điện cực.")
        cac_bang = self.duong_ragone(khoa)
        bang = vung_ung_dung.bang_truy_van({r: cac_bang[r] for r in chon}, dt_min=dt_min, dt_max=dt_max,
                                          pd_min=pd_min, ed_min=ed_min)
        for cot in ("J (A/g)", "I (mA)"):
            bang[cot] = bang[cot].str.replace(".", ",", regex=False)
        bang.attrs["canh_bao"] = _canh_bao_ragone(cac_bang)
        bang.attrs["ten_cot"] = {"dt* (s)": "Δt* (s)"}
        return bang

    def xuat_excel(self, kq: KetQuaDuDoan, duong_dan: Path) -> Path:
        duong_dan = Path(duong_dan)
        if duong_dan.suffix.lower() != ".xlsx":
            raise ValueError("Tên tệp dự đoán phải có đuôi .xlsx.")
        tt, dc = kq.mo_hinh, kq.dien_cuc
        thong_tin = {
            "Mô hình": tt.ten_hien_thi,
            "Cách tăng cường": tt.cach,
            "Số mẫu ảo (n_ao)": tt.n_ao,
            "σ_lặp (%)": tt.sigma_lap * 100,
            "Tham số": tt.tham_so,
            **{f"MAPE {kb} — {c} (%)": tt.mape.get(kb, {}).get(c, "Không có số liệu")
               for kb in ("KB1", "KB2") for c in ("Csp", "Pd")},
            **({"Mô hình cho khoảng 95% và đề xuất": kq.mo_hinh_khoang.ten_hien_thi}
               if kq.mo_hinh_khoang is not None else {}),
            "Tỉ lệ r": dc.ratio,
            "Khối lượng (mg)": dc.khoi_luong_mg,
            "Đơn vị": "; ".join(["I (mA)", *(TEN_COT[c] for c in _DON_VI)]),
            "Thời điểm xuất": datetime.now().astimezone().isoformat(timespec="seconds"),
            **{f"Giới hạn {i}": cau for i, cau in enumerate(CAU_GIOI_HAN, 1)},
            **{f"Cảnh báo {i}": cau for i, cau in enumerate(kq.canh_bao, 1)},
        }
        g = _dien_cuc(self._so_lieu, dc.ratio)
        with _ghi_tep(duong_dan), pd.ExcelWriter(duong_dan, engine="openpyxl") as writer:
            _doi_ten_cot(kq.bang).to_excel(writer, sheet_name="du_doan", index=False)
            pd.DataFrame(thong_tin.items(), columns=["Mục", "Giá trị"]).to_excel(
                writer, sheet_name="thong_tin", index=False)
            _doi_ten_cot(pd.DataFrame([kq.de_xuat])).to_excel(writer, sheet_name="de_xuat", index=False)
            if kq.bang_khoang is not None:
                _doi_ten_cot(kq.bang_khoang).to_excel(writer, sheet_name="khoang_95", index=False)
            _doi_ten_cot(g[_COT_DO]).to_excel(writer, sheet_name="so_lieu_do", index=False)
        return duong_dan

    def xuat_bang(self, bang: pd.DataFrame, duong_dan: Path) -> Path:
        duong_dan = Path(duong_dan)
        duoi = duong_dan.suffix.lower()
        if duoi not in (".xlsx", ".csv"):
            raise ValueError("Tên tệp bảng phải có đuôi .xlsx hoặc .csv.")
        bang_xuat = _doi_ten_cot(bang)
        with _ghi_tep(duong_dan):
            if duoi == ".xlsx":
                with pd.ExcelWriter(duong_dan, engine="openpyxl") as writer:
                    bang_xuat.to_excel(writer, sheet_name="bang", index=False)
                    pd.DataFrame({"Giới hạn sử dụng": CAU_GIOI_HAN}).to_excel(
                        writer, sheet_name="thong_tin", index=False)
            else:
                ghi_chu = " ".join(CAU_GIOI_HAN)
                if bang_xuat.empty:
                    bang_xuat.loc[0, "Giới hạn sử dụng"] = ghi_chu
                else:
                    bang_xuat["Giới hạn sử dụng"] = ghi_chu
                bang_xuat.to_csv(duong_dan, index=False, encoding="utf-8-sig")
        return duong_dan
