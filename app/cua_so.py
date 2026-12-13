"""Giao diện máy tính GCD-Predict và hàng đợi công việc nền."""
from __future__ import annotations

from collections.abc import Callable
from decimal import Decimal
from html import escape
from numbers import Real
from pathlib import Path
import re
import sys
import traceback
from typing import Any

import numpy as np
import pandas as pd
from PySide6.QtCore import QAbstractTableModel, QEvent, QModelIndex, QObject, QSize, Qt, QThread, Signal, Slot
from PySide6.QtGui import QBrush, QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QCheckBox, QComboBox, QFileDialog, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox, QPlainTextEdit, QPushButton,
    QRadioButton, QScrollArea, QSizePolicy, QSplitter, QStackedWidget, QTableView, QTabWidget,
    QTextBrowser, QVBoxLayout, QWidget,
)

from app.bieu_do import BieuDo, mau_dien_cuc
from app.giao_dien import kieu_hien_thi
from app.dich_vu import (
    CAU_GIOI_HAN, KHOA_DU_DOAN, KHOA_KHOANG, KHOA_MO_HINH, TEN_COT, TINH_NANG_MO_HINH, DichVu,
    KetQuaDuDoan, ThongTinMoHinh, TEN_MO_HINH_GON,
)


_NHAN_DANH_SACH = "10; 20; 30 hoặc 10, 20, 30. Dấu phẩy thập phân: 10,5; 20."
_XLSX = "Tệp Excel (*.xlsx)"
_CSV = "Tệp CSV (*.csv)"


_TOOLTIP_COT: dict[str, str] = {
    "ratio": "Tỉ lệ khối lượng hạt nano/graphene (r) của điện cực",
    "I_mA": "Cường độ dòng điện (mA); I = 1000 · J · m",
    "dong_mA": "Cường độ dòng điện (mA); I = 1000 · J · m",
    "J": "Mật độ dòng chuẩn hóa theo khối lượng hoạt chất (A/g)",
    "vi_tri": "Vị trí so với miền đo: đã đo, nội suy, hoặc NGOẠI SUY",
    "Csp": "Điện dung riêng dự đoán (F/g)",
    "Vbar": "Điện thế xả trung bình dự đoán V̄ (V)",
    "Ed": "Mật độ năng lượng Ed = Csp · 2,1² / 7,2 (Wh/kg)",
    "Pd": "Mật độ công suất Pd = 1000 · J · V̄ (W/kg)",
    "dt": "Thời gian xả Δt = 3600 · Ed / Pd (s)",
    "Csp_L95": "Biên dưới khoảng 95% của Csp (F/g), tính bằng mô hình có khoảng dự đoán (GP đa nhiệm)",
    "Csp_U95": "Biên trên khoảng 95% của Csp (F/g), tính bằng mô hình có khoảng dự đoán (GP đa nhiệm)",
    "Vbar_L95": "Biên dưới khoảng tin cậy 95% của V̄ (V) — chỉ có ở mô hình có khoảng dự đoán",
    "Vbar_U95": "Biên trên khoảng tin cậy 95% của V̄ (V) — chỉ có ở mô hình có khoảng dự đoán",
    "Ed_L95": "Biên dưới khoảng tin cậy 95% của Ed tại Pd trung vị (Wh/kg) — chỉ có ở mô hình có khoảng dự đoán",
    "Ed_U95": "Biên trên khoảng tin cậy 95% của Ed tại Pd trung vị (Wh/kg) — chỉ có ở mô hình có khoảng dự đoán",
    "Pd_L95": "Biên dưới khoảng tin cậy 95% của Pd tại Ed trung vị (W/kg) — chỉ có ở mô hình có khoảng dự đoán",
    "Pd_U95": "Biên trên khoảng tin cậy 95% của Pd tại Ed trung vị (W/kg) — chỉ có ở mô hình có khoảng dự đoán",
    "Csp_do": "Điện dung riêng đo thật trong phòng thí nghiệm tại mức dòng trùng khớp (F/g)",
    "Ed_do": "Mật độ năng lượng đo thật tại mức dòng trùng khớp (Wh/kg)",
    "Pd_do": "Mật độ công suất đo thật tại mức dòng trùng khớp (W/kg)",
    "hang_Csp": "Xếp hạng Csp trong các điện cực nằm trong miền đo (1 = cao nhất)",
    "hang_Pd": "Xếp hạng Pd trong các điện cực nằm trong miền đo (1 = cao nhất)",
    "vung": "Phân vùng theo Δt: công suất (< 10 s), trung gian (10–100 s), năng lượng (≥ 100 s)",
    "J (A/g)": "Khoảng mật độ dòng J trong miền đo thỏa điều kiện (A/g); ';' tách các khoảng rời",
    "I (mA)": "Khoảng dòng điện I trong miền đo thỏa điều kiện (mA); ';' tách các khoảng rời",
    "J* (A/g)": "Mật độ dòng J tại điểm tối ưu (*) trong miền thỏa điều kiện (Ed lớn nhất; khi lọc theo Ed thì Pd lớn nhất)",
    "I* (mA)": "Dòng điện I tại điểm tối ưu (*) trong miền thỏa điều kiện (Ed lớn nhất; khi lọc theo Ed thì Pd lớn nhất)",
    "Ed* (Wh/kg)": "Mật độ năng lượng Ed tại điểm tối ưu (*) trong miền thỏa điều kiện",
    "Pd* (W/kg)": "Mật độ công suất Pd tại điểm tối ưu (*) trong miền thỏa điều kiện",
    "dt* (s)": "Thời gian xả Δt tại điểm tối ưu (*) trong miền thỏa điều kiện",
}


def _tieu_de_hien_thi(cot: str, ten: str) -> str:
    if cot == "dt* (s)":
        return "Δt*\n(s)"
    if " tại " in ten:
        return ten.replace(" tại ", "\ntại ", 1)
    if " 95% (" in ten:
        return ten.replace(" 95% (", "\n95% (", 1)
    if ten.startswith("Hạng "):
        return ten.replace(" ", "\n", 1)
    if " (" in ten and "\n" not in ten:
        return ten.replace(" (", "\n(", 1)
    return ten


def _tooltip_cot(cot: str, ten: str) -> str:
    if cot == "Pd" and "kW/kg" in ten:
        return "Mật độ công suất trong miền đo (kW/kg)"
    if cot in _TOOLTIP_COT:
        return _TOOLTIP_COT[cot]
    if cot.startswith("Ed_"):
        muc = cot.removeprefix("Ed_")
        return f"Mật độ năng lượng Ed (Wh/kg) nội suy trên đường Ragone tại Pd = {muc} kW/kg"
    return ten

def phan_tich_so(text: str) -> list[float]:
    """Tách theo ';', khoảng trắng hoặc xuống dòng; bỏ phẩy cuối mỗi phần.

    Một dấu phẩy không kèm dấu chấm là dấu thập phân (1,5). Nếu có dấu
    chấm hoặc từ hai dấu phẩy trở lên, phẩy ngăn cách các số trong phần đó.
    """
    ket_qua = []
    try:
        for phan in re.split(r"[;\s]+", text.strip()):
            phan = phan.removesuffix(",")
            if not phan:
                continue
            if "." in phan or phan.count(",") >= 2:
                ket_qua.extend(float(so) for so in phan.split(","))
            else:
                ket_qua.append(float(phan.replace(",", ".")))
    except ValueError:
        raise ValueError(f"Danh sách có giá trị không phải số. Ví dụ: {_NHAN_DANH_SACH}") from None
    return ket_qua


def _so_don(text: str, nhan: str, *, tuy_chon: bool = False) -> float | None:
    text = text.strip()
    if not text:
        if tuy_chon:
            return None
        raise ValueError(f"Hãy nhập {nhan}.")
    try:
        return float(text.replace(",", "."))
    except ValueError:
        raise ValueError(f"{nhan} phải là một số, ví dụ 10 hoặc 0,5.") from None


def _hien_thi(gia_tri) -> str:
    if pd.isna(gia_tri):
        return "—"
    if isinstance(gia_tri, (bool, np.bool_)):
        return "có" if gia_tri else "không"
    if isinstance(gia_tri, Real):
        if abs(gia_tri) >= 1000:
            return f"{gia_tri:.0f}"
        return format(Decimal(f"{gia_tri:.4g}"), "f").replace(".", ",")
    return str(gia_tri)


class _MoHinhBang(QAbstractTableModel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.bang = pd.DataFrame()
        self._cot = ()
        self._cot_tooltip = ()
        self._vi_tri = None
        self._loi = None
        self._nen_ngoai = QBrush(QColor("#ffe9e7"))
        self._nen_loi = QBrush(QColor("#eeeeee"))
        self._chu_canh_bao = QBrush(QColor("#232323"))

    def dat_bang(self, bang: pd.DataFrame | None):
        self.beginResetModel()
        self.bang = bang if bang is not None else pd.DataFrame()
        ten_cot = self.bang.attrs.get("ten_cot", {})
        ten_day_du = [(cot, ten_cot.get(cot, TEN_COT.get(cot, cot))) for cot in self.bang.columns]
        self._cot = tuple(_tieu_de_hien_thi(cot, ten) for cot, ten in ten_day_du)
        self._cot_tooltip = tuple(_tooltip_cot(cot, ten) for cot, ten in ten_day_du)
        self._vi_tri = self.bang["vi_tri"].to_numpy() if "vi_tri" in self.bang else None
        self._loi = self.bang["khong_hop_le"].to_numpy() if "khong_hop_le" in self.bang else None
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.bang.index)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self._cot)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if orientation == Qt.Orientation.Horizontal:
            if role == Qt.ItemDataRole.DisplayRole:
                return self._cot[section]
            if role == Qt.ItemDataRole.ToolTipRole:
                return self._cot_tooltip[section]
        return super().headerData(section, orientation, role)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        hang = index.row()
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole):
            return _hien_thi(self.bang.iat[hang, index.column()])
        if role == Qt.ItemDataRole.TextAlignmentRole:
            if isinstance(self.bang.iat[hang, index.column()], Real):
                return Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        if role in (Qt.ItemDataRole.BackgroundRole, Qt.ItemDataRole.ForegroundRole):
            mau = None
            if self._loi is not None and self._loi[hang]:
                mau = self._nen_loi
            elif self._vi_tri is not None and self._vi_tri[hang] == "NGOẠI SUY":
                mau = self._nen_ngoai
            if mau is not None:
                return mau if role == Qt.ItemDataRole.BackgroundRole else self._chu_canh_bao
            cot = self.bang.columns[index.column()]
            if role == Qt.ItemDataRole.ForegroundRole and cot in ("Csp_do", "Ed_do", "Pd_do"):
                return QBrush(QColor("#006452"))
        if role == Qt.ItemDataRole.FontRole and self.bang.columns[index.column()] in ("Csp", "Ed", "Pd"):
            font = self.parent().font()
            font.setBold(True)
            return font
        return None


class _BangKetQua(QTableView):
    """Giữ đủ chỗ cho nội dung và chia đều phần dư cho các cột hiện."""

    def __init__(self):
        super().__init__()
        self._rong_cot = {}

    def do_cot(self):
        self._rong_cot.clear()
        self.resizeColumnsToContents()
        self._rong_cot = {i: self.columnWidth(i) + 8
                          for i in range(self.model().columnCount()) if not self.isColumnHidden(i)}
        self._chia_cot()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._chia_cot()

    def _chia_cot(self):
        if not self._rong_cot:
            return
        du = max(0, self.viewport().width() - sum(self._rong_cot.values()))
        them, le = divmod(du, len(self._rong_cot))
        for thu_tu, (cot, rong) in enumerate(self._rong_cot.items()):
            self.setColumnWidth(cot, rong + them + (thu_tu < le))


class _KhungBang(QStackedWidget):
    def __init__(self, thong_bao: str, *, an_cot_loi: bool = False):
        super().__init__()
        self._thong_bao = thong_bao
        self._an_cot_loi = an_cot_loi
        self._rong = QLabel(thong_bao, alignment=Qt.AlignmentFlag.AlignCenter, wordWrap=True)
        self._rong.setContentsMargins(12, 8, 12, 8)
        self.bang_nhin = _BangKetQua()
        self.mo_hinh = _MoHinhBang(self.bang_nhin)
        self.bang_nhin.setModel(self.mo_hinh)
        self.bang_nhin.setAlternatingRowColors(True)
        self.bang_nhin.verticalHeader().hide()
        self.bang_nhin.verticalHeader().setDefaultSectionSize(max(24, self.bang_nhin.fontMetrics().height() + 8))
        self.bang_nhin.horizontalHeader().setStretchLastSection(False)
        self.bang_nhin.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.addWidget(self._rong)
        self.addWidget(self.bang_nhin)

    @property
    def bang(self) -> pd.DataFrame:
        return self.mo_hinh.bang

    def dat_bang(self, bang: pd.DataFrame | None, thong_bao_rong: str = "Không có dòng kết quả."):
        self.mo_hinh.dat_bang(bang)
        for i in range(self.mo_hinh.columnCount()):
            self.bang_nhin.setColumnHidden(i, False)
        if self._an_cot_loi and "khong_hop_le" in self.bang:
            self.bang_nhin.setColumnHidden(self.bang.columns.get_loc("khong_hop_le"), True)
        if self.bang.empty:
            self._rong.setText(self._thong_bao if bang is None else thong_bao_rong)
            self.setCurrentWidget(self._rong)
        else:
            self.setCurrentWidget(self.bang_nhin)
            self.bang_nhin.do_cot()
            self.bang_nhin.scrollToTop()
            self.bang_nhin.horizontalScrollBar().setValue(0)


class _Worker(QObject):
    xong = Signal(object, object)
    loi = Signal(object, str, str)

    def __init__(self):
        super().__init__()
        self._dich_vu: DichVu | None = None

    @Slot(object, object)
    def thuc_hien(self, token, viec: Callable[[DichVu], Any]):
        try:
            if self._dich_vu is None:
                self._dich_vu = DichVu()
            ket_qua = viec(self._dich_vu)
        except ValueError as exc:
            self.loi.emit(token, str(exc), "")
        except Exception as exc:
            self.loi.emit(token, _thong_diep_loi(exc), _truy_vet(exc))
        else:
            self.xong.emit(token, ket_qua)


def _truy_vet(exc: Exception) -> str:
    return "".join(traceback.format_exception(exc, limit=-5))


def _thong_diep_loi(exc: Exception) -> str:
    if isinstance(exc, OSError):
        return "Không thể đọc hoặc ghi tệp. Hãy kiểm tra đường dẫn và quyền truy cập."
    return str(exc)


def _khung_canh_bao() -> tuple[QTextBrowser, QTextBrowser]:
    """Dải cảnh báo màu vàng, chỉ hiện khi lần tính có cảnh báo."""
    noi_dung = QTextBrowser()
    noi_dung.setObjectName("canhBao")
    noi_dung.setMaximumHeight(80)
    noi_dung.setMinimumHeight(40)
    noi_dung.hide()
    return noi_dung, noi_dung


def _hien_canh_bao(o: QTextBrowser, *ds_canh_bao):
    cac_cau = dict.fromkeys(cau for danh_sach in ds_canh_bao for cau in danh_sach)
    o.setPlainText("\n".join(f"⚠  {cau}" for cau in cac_cau))
    o.setVisible(bool(cac_cau))


def _canh_bao_bang(bang: pd.DataFrame):
    return bang.attrs.get("canh_bao", [])


def _tach_doc(*khung: QWidget, ty_le=(1, 1)) -> QSplitter:
    bo_tach = QSplitter(Qt.Orientation.Vertical)
    bo_tach.setChildrenCollapsible(False)
    for i, w in enumerate(khung):
        bo_tach.addWidget(w)
        bo_tach.setStretchFactor(i, ty_le[i])
    return bo_tach


def _tach_ngang(trai: QWidget, phai: QWidget, *, ty_le=(1, 1), kich_thuoc=(600, 640)) -> QSplitter:
    bo_tach = QSplitter(Qt.Orientation.Horizontal)
    bo_tach.setChildrenCollapsible(False)
    bo_tach.addWidget(trai)
    bo_tach.addWidget(phai)
    bo_tach.setStretchFactor(0, ty_le[0])
    bo_tach.setStretchFactor(1, ty_le[1])
    bo_tach.setSizes(list(kich_thuoc))
    return bo_tach


def _nhan_mo_hinh() -> QLabel:
    """Nhãn nhỏ ở đầu mỗi tab cho biết tính năng đó dùng mô hình nào."""
    nhan = QLabel("Mô hình: đang nạp…", textFormat=Qt.TextFormat.PlainText)
    nhan.setObjectName("moHinh")
    nhan.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
    return nhan


def _o_mau(mau: str, co: int = 12) -> QIcon:
    anh = QPixmap(co, co)
    anh.fill(QColor(mau))
    return QIcon(anh)


def _vung_bang(ten: str, bang: _KhungBang, nut_xuat: QPushButton | None = None) -> QWidget:
    khung = QWidget()
    bo_cuc = QVBoxLayout(khung)
    bo_cuc.setContentsMargins(0, 0, 0, 0)
    dau = QHBoxLayout()
    nhan = QLabel(ten)
    nhan.setObjectName("tieuDe")
    font = nhan.font()
    font.setBold(True)
    nhan.setFont(font)
    dau.addWidget(nhan, 1)
    if nut_xuat is not None:
        dau.addWidget(nut_xuat)
    bo_cuc.addLayout(dau)
    bo_cuc.addWidget(bang, 1)
    return khung


class _BoCucChinh(QVBoxLayout):
    def hasHeightForWidth(self):
        # Cho vùng cuộn dùng chiều cao tối thiểu của tab thay vì chiều cao gợi ý của hai hình.
        return False


class CuaSoChinh(QMainWindow):
    _gui_viec = Signal(object, object)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("GCD-Predict — Dự đoán điện cực siêu tụ")
        self.resize(1280, 800)
        self._khi_xong: Callable[[Any], None] | None = None
        self._dang_tinh = False
        self._so_viec = 0
        self._token: tuple[str | None, int] | None = None
        self._dang_dong = False
        self._can_tai_vung = True
        self._can_tai_ragone = True
        self._duong_ragone: dict[float, pd.DataFrame] = {}
        self._kq_du_doan: KetQuaDuDoan | None = None
        self._so_lieu_do = pd.DataFrame()
        self._mo_hinh: dict[str, ThongTinMoHinh] = {}
        self._nhan_cac_tab: list[tuple[QLabel, tuple[str, ...]]] = []

        trung_tam = QWidget()
        trung_tam.setObjectName("trungTam")
        cuon = QScrollArea()
        cuon.setFrameShape(QScrollArea.Shape.NoFrame)
        cuon.setWidgetResizable(True)
        cuon.setWidget(trung_tam)
        self.setCentralWidget(cuon)
        bo_cuc = _BoCucChinh(trung_tam)
        bo_cuc.setContentsMargins(16, 10, 16, 6)
        bo_cuc.setSpacing(8)
        dau = QHBoxLayout()
        ten_app = QLabel("GCD-Predict")
        ten_app.setObjectName("tenApp")
        phu_de = QLabel("Dự đoán Csp, Ed, Pd của điện cực siêu tụ graphene/hạt nano")
        phu_de.setObjectName("phuDe")
        dau.addWidget(ten_app)
        dau.addSpacing(10)
        dau.addWidget(phu_de, 1, Qt.AlignmentFlag.AlignBottom)
        self.nut_thong_tin = QPushButton("Mô hình được dùng…")
        self.nut_thong_tin.setToolTip("Ứng dụng tự chọn mô hình phù hợp cho từng tính năng; bấm để xem chi tiết.")
        dau.addWidget(self.nut_thong_tin)
        self.phong_to = QComboBox()
        self.phong_to.addItems(["100%", "125%", "150%"])
        dau.addSpacing(10)
        nhan = QLabel("Cỡ &chữ")
        nhan.setBuddy(self.phong_to)
        dau.addWidget(nhan)
        dau.addWidget(self.phong_to)
        bo_cuc.addLayout(dau)

        self.cac_tab = QTabWidget()
        self.cac_tab.addTab(self._tao_tab_du_doan(), "Dự đoán")
        self.cac_tab.addTab(self._tao_tab_so_sanh(), "So sánh 8 điện cực")
        self._tab_ragone = self._tao_tab_ragone()
        self.cac_tab.addTab(self._tab_ragone, "Đường cong Ragone")
        self._tab_ung_dung = self._tao_tab_ung_dung()
        self.cac_tab.addTab(self._tab_ung_dung, "Chọn theo ứng dụng")
        self.cac_tab.addTab(self._tao_tab_so_do(), "Số liệu đo")
        self.huong_dan = QTextBrowser()
        self.huong_dan.document().setDocumentMargin(14)
        self.cac_tab.addTab(self.huong_dan, "Hướng dẫn")
        bo_cuc.addWidget(self.cac_tab, 1)
        chan = QLabel("Lưu ý: " + " ".join(CAU_GIOI_HAN), textFormat=Qt.TextFormat.PlainText, wordWrap=True)
        chan.setObjectName("chanTrang")
        bo_cuc.addWidget(chan)
        self._cap_nhat_huong_dan()
        for nut in (self.nut_du_doan, self.nut_so_sanh, self.nut_truy_van, self.nut_ve_lai_ragone):
            nut.setObjectName("chinh")
        self.da_hieu.setObjectName("goiY")
        self.phong_to.currentIndexChanged.connect(self._doi_co_chu)
        self._doi_co_chu()

        self.nut_thong_tin.clicked.connect(self._thong_tin_mo_hinh)
        self.cac_tab.currentChanged.connect(self._tai_tab_neu_can)
        self._luong = QThread(self)
        self._worker = _Worker()
        self._worker.moveToThread(self._luong)
        self._gui_viec.connect(self._worker.thuc_hien, Qt.ConnectionType.QueuedConnection)
        self._worker.xong.connect(self._nhan_ket_qua)
        self._worker.loi.connect(self._nhan_loi)
        self._luong.finished.connect(self._worker.deleteLater)
        self._luong.start()
        self._yeu_cau(self._doc_du_lieu_khoi_tao, self._hien_du_lieu_khoi_tao)

    @Slot()
    def _doi_co_chu(self):
        co = (15, 19, 23)[self.phong_to.currentIndex()]
        self.setStyleSheet(kieu_hien_thi(co))
        for hop in (self.chon_dien_cuc, self.loc_so_do):
            hop.setMinimumWidth(hop.sizeHint().width() + 2 * co)
        self.nhap_danh_sach.setFixedHeight(3 * co + 16)
        for bang in self.findChildren(_BangKetQua):
            bang.verticalHeader().setDefaultSectionSize(2 * co + 6)
            if bang.model().rowCount():
                bang.do_cot()
        for o in (self.canh_bao, self.canh_bao_so_sanh, self.canh_bao_ragone, self.canh_bao_ung_dung):
            o.setMaximumHeight(5 * co)
            o.setMinimumHeight(2 * co + 8)
        for o in self._loc_ragone.values():
            o.setIconSize(QSize(co, co))
        for ve in self.findChildren(BieuDo):
            ve.dat_co_chu(co)

    def _tao_tab_du_doan(self) -> QWidget:
        tab = QWidget()
        bo_cuc = QVBoxLayout(tab)
        bo_cuc.addWidget(self._dang_ky_nhan(KHOA_DU_DOAN, KHOA_KHOANG))
        dong = QHBoxLayout()
        self.chon_dien_cuc = QComboBox()
        self.chon_dien_cuc.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        nhan = QLabel("&Điện cực:")
        nhan.setBuddy(self.chon_dien_cuc)
        dong.addWidget(nhan)
        dong.addWidget(self.chon_dien_cuc)
        self.chon_mA = QRadioButton("I (mA)")
        chon_J = QRadioButton("J (A/g)")
        self._don_vi = QButtonGroup(tab)
        self._don_vi.addButton(self.chon_mA)
        self._don_vi.addButton(chon_J)
        self.chon_mA.setChecked(True)
        dong.addSpacing(12)
        dong.addWidget(QLabel("Đơn vị:"))
        dong.addWidget(self.chon_mA)
        dong.addWidget(chon_J)
        dong.addStretch()
        bo_cuc.addLayout(dong)
        dong = QHBoxLayout()
        self.nhap_danh_sach = QPlainTextEdit(placeholderText=_NHAN_DANH_SACH)
        self.nhap_danh_sach.setTabChangesFocus(True)
        self.nhap_danh_sach.setFixedHeight(self.nhap_danh_sach.fontMetrics().lineSpacing() * 2 + 14)
        self.nhap_danh_sach.setToolTip(
            "Tách bằng dấu chấm phẩy, khoảng trắng hoặc xuống dòng; bỏ dấu phẩy ở cuối mỗi phần. "
            "Một dấu phẩy (1,5) là dấu thập phân; có dấu chấm (1.5,2.5) hoặc có nhiều dấu phẩy "
            "(10,20,30) thì dấu phẩy tách các số.\n"
            "Nhấn Enter để dự đoán (Shift+Enter để xuống dòng)."
        )
        self.nhap_danh_sach.installEventFilter(self)
        nhan = QLabel("&Danh sách dòng:")
        nhan.setBuddy(self.nhap_danh_sach)
        self.nut_du_doan = QPushButton("Dự đoán")
        self.nut_luoi = QPushButton("Lưới đầy đủ trong miền đo")
        dong.addWidget(nhan)
        o_nhap = QVBoxLayout()
        o_nhap.addWidget(self.nhap_danh_sach)
        self.da_hieu = QLabel("Đã hiểu: —", wordWrap=True, textFormat=Qt.TextFormat.PlainText)
        self.da_hieu.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        o_nhap.addWidget(self.da_hieu)
        dong.addLayout(o_nhap, 1)
        dong.addWidget(self.nut_du_doan)
        dong.addWidget(self.nut_luoi)
        bo_cuc.addLayout(dong)

        self.bang_du_doan = _KhungBang("Nhập dòng hoặc chọn lưới đầy đủ để dự đoán.", an_cot_loi=True)
        self.nut_xuat_excel = QPushButton("Xuất Excel…")
        trai = _vung_bang("Kết quả dự đoán", self.bang_du_doan, self.nut_xuat_excel)
        self.de_xuat = QLabel("Chưa có kết quả.", wordWrap=True, textFormat=Qt.TextFormat.PlainText)
        de_xuat = QGroupBox("Đề xuất mức đo tiếp theo (GP đa nhiệm)")
        QVBoxLayout(de_xuat).addWidget(self.de_xuat)
        trai.layout().addWidget(de_xuat)
        canh_bao, self.canh_bao = _khung_canh_bao()
        trai.layout().addWidget(canh_bao)

        self.bieu_do_csp_J = BieuDo("Điện dung riêng theo mật độ dòng")
        self.bieu_do_ragone = BieuDo("Đồ thị Ragone (Ed theo Pd)")
        bo_cuc.addWidget(_tach_ngang(trai, _tach_doc(self.bieu_do_csp_J, self.bieu_do_ragone),
                                     ty_le=(4, 3), kich_thuoc=(700, 540)), 1)
        self.nut_du_doan.clicked.connect(self._du_doan_nhap)
        self.nut_luoi.clicked.connect(self._du_doan_luoi)
        self.nut_xuat_excel.clicked.connect(self._xuat_du_doan)
        self.nhap_danh_sach.textChanged.connect(self._cap_nhat_da_hieu)
        self._don_vi.buttonClicked.connect(self._cap_nhat_da_hieu)
        QWidget.setTabOrder(self.chon_dien_cuc, self.chon_mA)
        QWidget.setTabOrder(self.chon_mA, chon_J)
        QWidget.setTabOrder(chon_J, self.nhap_danh_sach)
        QWidget.setTabOrder(self.nhap_danh_sach, self.nut_du_doan)
        QWidget.setTabOrder(self.nut_du_doan, self.nut_luoi)
        QWidget.setTabOrder(self.nut_luoi, self.nut_xuat_excel)
        return tab

    def _tao_tab_so_sanh(self) -> QWidget:
        tab = QWidget()
        bo_cuc = QVBoxLayout(tab)
        bo_cuc.addWidget(self._dang_ky_nhan(KHOA_DU_DOAN))
        dong = QHBoxLayout()
        self.nhap_J = QLineEdit(placeholderText="Ví dụ: 10")
        nhan = QLabel("Mật độ &dòng J (A/g):")
        nhan.setBuddy(self.nhap_J)
        self.nut_so_sanh = QPushButton("So sánh")
        dong.addWidget(nhan)
        dong.addWidget(self.nhap_J)
        dong.addWidget(self.nut_so_sanh)
        dong.addStretch(1)
        bo_cuc.addLayout(dong)

        self.bang_so_sanh = _KhungBang("Nhập J để so sánh 8 điện cực.", an_cot_loi=True)
        self.nut_xuat_so_sanh = self._nut_xuat_bang(self.bang_so_sanh, "so_sanh_8_dien_cuc")
        trai = _vung_bang("So sánh tại cùng J", self.bang_so_sanh, self.nut_xuat_so_sanh)
        self.bieu_do_cot = BieuDo("Điện dung riêng tại cùng mật độ dòng")
        bo_cuc.addWidget(_tach_ngang(trai, self.bieu_do_cot, ty_le=(1, 1), kich_thuoc=(700, 560)), 1)
        canh_bao, self.canh_bao_so_sanh = _khung_canh_bao()
        bo_cuc.addWidget(canh_bao)
        self.nut_so_sanh.clicked.connect(self._so_sanh)
        self.nhap_J.returnPressed.connect(self.nut_so_sanh.click)
        QWidget.setTabOrder(self.nhap_J, self.nut_so_sanh)
        QWidget.setTabOrder(self.nut_so_sanh, self.nut_xuat_so_sanh)
        return tab

    def _tao_tab_ragone(self) -> QWidget:
        tab = QWidget()
        bo_cuc = QVBoxLayout(tab)
        bo_cuc.addWidget(self._dang_ky_nhan(KHOA_DU_DOAN))
        ben_trai = QWidget()
        ben_trai.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred)
        cot_trai = QVBoxLayout(ben_trai)
        cot_trai.setContentsMargins(0, 0, 0, 0)
        hop_dc = QGroupBox("Điện cực")
        self._cot_ragone = QVBoxLayout(hop_dc)
        self._loc_ragone: dict[float, QCheckBox] = {}
        hang_nut = QHBoxLayout()
        self.nut_chon_het = QPushButton("Tất cả")
        self.nut_bo_chon = QPushButton("Bỏ chọn")
        hang_nut.addWidget(self.nut_chon_het)
        hang_nut.addWidget(self.nut_bo_chon)
        self._cot_ragone.addLayout(hang_nut)
        cot_trai.addWidget(hop_dc)
        hop_hien = QGroupBox("Hiển thị")
        cot_hien = QVBoxLayout(hop_hien)
        self.hien_do_ragone = QCheckBox("Số đo thật (vòng tròn)")
        self.hien_dt_ragone = QCheckBox("Đường thời gian xả Δt")
        for o in (self.hien_do_ragone, self.hien_dt_ragone):
            o.setChecked(True)
            cot_hien.addWidget(o)
        cot_trai.addWidget(hop_hien)
        self.nut_ve_lai_ragone = QPushButton("Tính lại")
        self.nut_ve_lai_ragone.setToolTip("Đường Ragone tự tính khi mở tab; bấm nếu muốn tính lại.")
        self.nut_luu_ragone = QPushButton("Lưu ảnh PNG…")
        cot_trai.addWidget(self.nut_luu_ragone)
        cot_trai.addStretch(1)
        goi_y = QLabel("Đường liền: dự đoán trên lưới mịn trong miền đo của từng điện cực "
                       "(không ngoại suy). Đường chấm: các điểm có cùng thời gian xả Δt.", wordWrap=True)
        goi_y.setObjectName("goiY")
        cot_trai.addWidget(goi_y)
        self.bieu_do_ragone_8 = BieuDo("Đường cong Ragone sẽ hiện khi mô hình tính xong.")
        self.bang_cung_pd = _KhungBang("Chưa có bảng Ed tại cùng Pd.")
        self.nut_xuat_cung_pd = self._nut_xuat_bang(self.bang_cung_pd, "ed_cung_pd")
        phai = _tach_doc(self.bieu_do_ragone_8,
                         _vung_bang("Ed tại cùng Pd (đọc trên đường Ragone)", self.bang_cung_pd,
                                    self.nut_xuat_cung_pd), ty_le=(3, 2))
        phai.setSizes([600, 400])
        bo_cuc.addWidget(_tach_ngang(ben_trai, phai, ty_le=(0, 1), kich_thuoc=(230, 1000)), 1)
        canh_bao, self.canh_bao_ragone = _khung_canh_bao()
        bo_cuc.addWidget(canh_bao)
        self.nut_chon_het.clicked.connect(lambda: self._chon_ragone(True))
        self.nut_bo_chon.clicked.connect(lambda: self._chon_ragone(False))
        for o in (self.hien_do_ragone, self.hien_dt_ragone):
            o.toggled.connect(self._ve_ragone_8)
        self.nut_luu_ragone.clicked.connect(self._luu_ragone)
        self.nut_ve_lai_ragone.clicked.connect(self._tinh_lai_ragone)
        return tab

    def _tao_tab_ung_dung(self) -> QWidget:
        tab = QWidget()
        bo_cuc = QVBoxLayout(tab)
        bo_cuc.addWidget(self._dang_ky_nhan(KHOA_DU_DOAN))
        nhanh = QHBoxLayout()
        nhanh.addWidget(QLabel("Ví dụ nhanh:"))
        self.nut_phanh = QPushButton("Phanh tái sinh (Δt ≤ 10 s)")
        self.nut_du_phong = QPushButton("Nguồn dự phòng (Δt ≥ 100 s)")
        nhanh.addWidget(self.nut_phanh)
        nhanh.addWidget(self.nut_du_phong)
        nhanh.addStretch(1)
        bo_cuc.addLayout(nhanh)

        dieu_kien = QGroupBox("Điều kiện tìm trong miền đo")
        dong = QHBoxLayout(dieu_kien)
        self._loai_truy_van = QButtonGroup(dieu_kien)
        self._o_dieu_kien = QStackedWidget()
        self.nhap_dt_min = QLineEdit(placeholderText="Để trống nếu không có")
        self.nhap_dt_max = QLineEdit(placeholderText="Để trống nếu không có")
        self.nhap_pd_min = QLineEdit(placeholderText="Ví dụ: 1000")
        self.nhap_ed_min = QLineEdit(placeholderText="Ví dụ: 20")
        cac_loai = (
            ("Δt", (("Tối thiểu (s)", self.nhap_dt_min), ("Tối đa (s)", self.nhap_dt_max))),
            ("Pd", (("Tối thiểu (W/kg)", self.nhap_pd_min),)),
            ("Ed", (("Tối thiểu (Wh/kg)", self.nhap_ed_min),)),
        )
        for i, (ten, cac_o) in enumerate(cac_loai):
            nut = QRadioButton(ten)
            self._loai_truy_van.addButton(nut, i)
            nut.setChecked(i == 0)
            dong.addWidget(nut)
            trang = QWidget()
            o = QHBoxLayout(trang)
            o.setContentsMargins(8, 0, 0, 0)
            for nhan_o, truong in cac_o:
                nhan = QLabel(nhan_o)
                nhan.setBuddy(truong)
                o.addWidget(nhan)
                o.addWidget(truong, 1)
            self._o_dieu_kien.addWidget(trang)
        self._loai_truy_van.idClicked.connect(self._doi_loai_truy_van)
        dong.addWidget(self._o_dieu_kien, 1)
        self.nut_truy_van = QPushButton("Tìm mức dòng")
        dong.addWidget(self.nut_truy_van)
        bo_cuc.addWidget(dieu_kien)
        self._hang_loc = QHBoxLayout()
        self._hang_loc.addWidget(QLabel("Điện cực:"))
        self._loc_ung_dung: dict[float, QCheckBox] = {}
        bo_cuc.addLayout(self._hang_loc)
        self.bang_truy_van = _KhungBang("Chọn điều kiện để tìm các mức dòng phù hợp.")
        self.bang_vung = _KhungBang("Chưa có bảng phân vùng cho mô hình này.")
        self.nut_xuat_truy_van = self._nut_xuat_bang(self.bang_truy_van, "dong_theo_ung_dung")
        self.nut_xuat_vung = self._nut_xuat_bang(self.bang_vung, "vung_ung_dung")
        bo_cuc.addWidget(_tach_doc(
            _vung_bang("Mức dòng thỏa điều kiện", self.bang_truy_van, self.nut_xuat_truy_van),
            _vung_bang("Phân vùng mặc định · mốc 10 s và 100 s", self.bang_vung, self.nut_xuat_vung),
        ), 1)
        canh_bao, self.canh_bao_ung_dung = _khung_canh_bao()
        bo_cuc.addWidget(canh_bao)
        self.nut_phanh.clicked.connect(self._chon_phanh)
        self.nut_du_phong.clicked.connect(self._chon_du_phong)
        self.nut_truy_van.clicked.connect(self._truy_van)
        for _, cac_o in cac_loai:
            for _, truong in cac_o:
                truong.returnPressed.connect(self.nut_truy_van.click)
        QWidget.setTabOrder(self.nut_phanh, self.nut_du_phong)
        cac_nut_loai = [self._loai_truy_van.button(i) for i in range(3)]
        QWidget.setTabOrder(self.nut_du_phong, cac_nut_loai[0])
        QWidget.setTabOrder(cac_nut_loai[0], cac_nut_loai[1])
        QWidget.setTabOrder(cac_nut_loai[1], cac_nut_loai[2])
        QWidget.setTabOrder(cac_nut_loai[2], self.nhap_dt_min)
        QWidget.setTabOrder(self.nhap_dt_min, self.nhap_dt_max)
        QWidget.setTabOrder(self.nhap_dt_max, self.nhap_pd_min)
        QWidget.setTabOrder(self.nhap_pd_min, self.nhap_ed_min)
        QWidget.setTabOrder(self.nhap_ed_min, self.nut_truy_van)
        return tab

    def _tao_tab_so_do(self) -> QWidget:
        tab = QWidget()
        bo_cuc = QVBoxLayout(tab)
        dong = QHBoxLayout()
        self.loc_so_do = QComboBox()
        self.loc_so_do.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.loc_so_do.addItem("Tất cả điện cực", None)
        nhan = QLabel("&Lọc số liệu đo:")
        nhan.setBuddy(self.loc_so_do)
        dong.addWidget(nhan)
        dong.addWidget(self.loc_so_do)
        dong.addStretch(1)
        bo_cuc.addLayout(dong)
        self.bang_so_do = _KhungBang("Chưa nạp số liệu đo.")
        bo_cuc.addWidget(self.bang_so_do, 1)
        self.loc_so_do.currentIndexChanged.connect(self._loc_so_lieu_do)
        return tab

    @staticmethod
    def _doc_du_lieu_khoi_tao(dv: DichVu):
        return (dv.danh_sach_mo_hinh(), dv.danh_sach_dien_cuc(), dv.so_lieu_do(),
                dv.thu_muc_best, dv.loi_mo_hinh)

    def _hien_du_lieu_khoi_tao(self, du_lieu):
        mo_hinh, dien_cuc, self._so_lieu_do, thu_muc_best, loi_mo_hinh = du_lieu
        self._mo_hinh = {tt.khoa: tt for tt in mo_hinh}
        self._cap_nhat_nhan_mo_hinh()
        for thu_tu, dc in enumerate(sorted(dien_cuc, key=lambda d: d.ratio)):
            o = QCheckBox(f"r = {_hien_thi(dc.ratio)}")
            o.setIcon(_o_mau(mau_dien_cuc(thu_tu)))
            o.setChecked(True)
            o.toggled.connect(self._ve_ragone_8)
            self._cot_ragone.insertWidget(self._cot_ragone.count() - 1, o)
            self._loc_ragone[dc.ratio] = o
        for dc in dien_cuc:
            self.chon_dien_cuc.addItem(dc.nhan, dc.ratio)
            self.loc_so_do.addItem(dc.nhan, dc.ratio)
            o = QCheckBox(f"r = {_hien_thi(dc.ratio)}")
            o.setChecked(True)
            self._hang_loc.addWidget(o)
            self._loc_ung_dung[dc.ratio] = o
        for hop in (self.chon_dien_cuc, self.loc_so_do):
            # Chừa lề cho mục được chọn và thanh cuộn của danh sách trên Windows.
            hop.setMinimumWidth(hop.sizeHint().width() + 2 * hop.fontMetrics().height())
        self.chon_dien_cuc.currentIndexChanged.connect(self._xoa_du_doan)
        truoc = self.nut_truy_van
        for dc in dien_cuc:
            o = self._loc_ung_dung[dc.ratio]
            QWidget.setTabOrder(truoc, o)
            truoc = o
        self._hang_loc.addStretch(1)
        i = self.chon_dien_cuc.findData(0.1)
        if i >= 0:
            self.chon_dien_cuc.setCurrentIndex(i)
        self._loc_so_lieu_do()
        self.bieu_do_csp_J.so_lieu_do = self._so_lieu_do
        self.bieu_do_ragone.so_lieu_do = self._so_lieu_do
        self._cap_nhat_huong_dan()
        if loi_mo_hinh:
            self._hien_loi("Không đọc được thông tin một số mô hình",
                           "\n".join(f"• {loi}" for loi in loi_mo_hinh))
        if KHOA_DU_DOAN not in self._mo_hinh:
            vi_du = " hoặc ".join(f"best_{khoa}" for khoa in KHOA_MO_HINH)
            self._hien_loi("Không tìm thấy mô hình", (
                f"Thư mục đang tìm:\n{thu_muc_best}\n\n"
                "Hãy đặt cả hai tệp cùng tên gốc, một tệp .joblib và một tệp .json, vào thư mục này.\n"
                f"Tên gốc được chấp nhận: {vi_du}.\n\n"
                "Chỉ dùng tệp mô hình từ nguồn tin cậy, sau đó mở lại ứng dụng."
            ))

    @Slot()
    def _loc_so_lieu_do(self):
        ratio = self.loc_so_do.currentData()
        bang = self._so_lieu_do
        if ratio is not None:
            bang = bang.loc[bang["ratio"] == ratio]
        self.bang_so_do.dat_bang(bang)

    def _dang_ky_nhan(self, *cac_khoa: str) -> QLabel:
        nhan = _nhan_mo_hinh()
        self._nhan_cac_tab.append((nhan, cac_khoa))
        return nhan

    def _ten_ngan(self, khoa: str) -> str:
        tt = self._mo_hinh.get(khoa)
        return TEN_MO_HINH_GON.get(tt.mo_hinh, tt.mo_hinh) if tt else "không có"

    def _cap_nhat_nhan_mo_hinh(self):
        for nhan, cac_khoa in self._nhan_cac_tab:
            chinh = f"Mô hình tự chọn: {self._ten_ngan(cac_khoa[0])} (điểm tổng hợp tốt nhất)"
            if len(cac_khoa) > 1:
                chinh += f"  ·  khoảng 95% và đề xuất đo: {self._ten_ngan(cac_khoa[1])}"
            nhan.setText(chinh)

    def _cap_nhat_nut(self):
        san_sang = not self._dang_tinh and KHOA_DU_DOAN in self._mo_hinh
        for nut in (self.chon_dien_cuc, self.nut_du_doan, self.nut_luoi, self.nut_so_sanh,
                    self.nut_truy_van, self.nut_phanh, self.nut_du_phong, self.nut_ve_lai_ragone):
            nut.setEnabled(san_sang)
        self.nut_thong_tin.setEnabled(bool(self._mo_hinh))
        self.nut_luu_ragone.setEnabled(bool(self._duong_ragone))
        self.nut_xuat_excel.setEnabled(san_sang and self._kq_du_doan is not None)
        for nut, bang in ((self.nut_xuat_so_sanh, self.bang_so_sanh),
                         (self.nut_xuat_cung_pd, self.bang_cung_pd),
                         (self.nut_xuat_truy_van, self.bang_truy_van),
                         (self.nut_xuat_vung, self.bang_vung)):
            nut.setEnabled(san_sang and not bang.bang.empty)

    def _yeu_cau(self, viec: Callable[[DichVu], Any], khi_xong: Callable[[Any], None]):
        if self._dang_tinh or self._dang_dong:
            return
        self._dang_tinh = True
        self._so_viec += 1
        self._token = self._so_viec
        self._khi_xong = khi_xong
        self._cap_nhat_nut()
        self.statusBar().showMessage("Đang tính…")
        self._gui_viec.emit(self._token, viec)

    def _ket_thuc_viec(self, thong_bao: str = "Xong"):
        self._token = None
        self._khi_xong = None
        self._dang_tinh = False
        self.statusBar().showMessage(thong_bao)
        self._cap_nhat_nut()
        if thong_bao == "Xong":
            self._tai_tab_neu_can()

    def _kiem_token(self, token) -> bool:
        return not self._dang_dong and token == self._token

    @Slot(object, object)
    def _nhan_ket_qua(self, token, ket_qua):
        if not self._kiem_token(token):
            return
        try:
            self._khi_xong(ket_qua)
        except ValueError as exc:
            self._nhan_loi(token, str(exc), "")
        except Exception as exc:
            self._nhan_loi(token, _thong_diep_loi(exc), _truy_vet(exc))
        else:
            self._ket_thuc_viec()

    @Slot(object, str, str)
    def _nhan_loi(self, token, thong_bao: str, chi_tiet: str):
        if not self._kiem_token(token):
            return
        self._hien_loi("Không thực hiện được" if chi_tiet else "Dữ liệu chưa hợp lệ",
                       thong_bao, chi_tiet)
        self._ket_thuc_viec("Có lỗi")

    def _loi_nhap(self, exc: ValueError):
        self._hien_loi("Dữ liệu chưa hợp lệ", str(exc))
        self.statusBar().showMessage("Có lỗi")

    def _hien_loi(self, tieu_de: str, thong_bao: str, chi_tiet: str = ""):
        hop = QMessageBox(self)
        hop.setWindowTitle(tieu_de)
        hop.setIcon(QMessageBox.Icon.Critical if chi_tiet else QMessageBox.Icon.Warning)
        hop.setTextFormat(Qt.TextFormat.PlainText)
        hop.setText(thong_bao or "Có lỗi trong khi thực hiện thao tác.")
        if chi_tiet:
            hop.setDetailedText(chi_tiet)
        hop.exec()

    @Slot()
    def _xoa_du_doan(self):
        self._kq_du_doan = None
        self.bang_du_doan.dat_bang(None)
        self.bieu_do_csp_J.xoa()
        self.bieu_do_ragone.xoa()
        self.de_xuat.setText("Chưa có kết quả.")
        _hien_canh_bao(self.canh_bao)
        self.nut_xuat_excel.setEnabled(False)
        self._cap_nhat_da_hieu()

    @Slot()
    def _du_doan_nhap(self):
        try:
            gia_tri = phan_tich_so(self.nhap_danh_sach.toPlainText())
        except ValueError as exc:
            self.da_hieu.setText("Đã hiểu: — (danh sách không hợp lệ)")
            self._loi_nhap(exc)
        else:
            self._du_doan(gia_tri)

    @Slot()
    def _du_doan_luoi(self):
        self.da_hieu.setText("Đã hiểu: lưới đầy đủ trong miền đo")
        self._du_doan(None)

    def _du_doan(self, gia_tri: list[float] | None):
        ratio = self.chon_dien_cuc.currentData()
        don_vi = "mA" if self.chon_mA.isChecked() else "A/g"
        if gia_tri is not None:
            self.da_hieu.setText(self._dinh_dang_da_hieu(gia_tri, don_vi))
        self._yeu_cau(lambda dv: dv.du_doan_tu_dong(ratio, gia_tri, don_vi), self._hien_du_doan)

    def eventFilter(self, obj, event):
        if obj is self.nhap_danh_sach and event.type() == QEvent.Type.KeyPress:
            if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                if not (event.modifiers() & Qt.KeyboardModifier.ShiftModifier):
                    if self.nut_du_doan.isEnabled():
                        self.nut_du_doan.click()
                    return True
        return super().eventFilter(obj, event)

    @staticmethod
    def _dinh_dang_da_hieu(gia_tri: list[float], don_vi: str) -> str:
        if not gia_tri:
            return "Đã hiểu: — (chưa nhập số)"
        if any(not np.isfinite(so) or so <= 0 for so in gia_tri):
            return "Đã hiểu: danh sách chưa hợp lệ (chỉ nhập số hữu hạn > 0)"
        cac_so = [
            format(Decimal(str(so)), "f").removesuffix(".0").replace(".", ",")
            for so in gia_tri[:12]
        ]
        if len(gia_tri) > 12:
            return f"Đã hiểu: {'; '.join(cac_so)}; … (tổng {len(gia_tri)} giá trị) {don_vi}"
        return f"Đã hiểu: {'; '.join(cac_so)} {don_vi}"

    @Slot()
    def _cap_nhat_da_hieu(self):
        text = self.nhap_danh_sach.toPlainText().strip()
        if not text:
            self.da_hieu.setText("Đã hiểu: —")
            return
        don_vi = "mA" if self.chon_mA.isChecked() else "A/g"
        try:
            gia_tri = phan_tich_so(text)
        except ValueError:
            self.da_hieu.setText("Đã hiểu: danh sách chưa hợp lệ (không phải số)")
            return
        if not gia_tri:
            self.da_hieu.setText("Đã hiểu: —")
            return
        self.da_hieu.setText(self._dinh_dang_da_hieu(gia_tri, don_vi))

    @Slot(int)
    def _doi_loai_truy_van(self, chi_so: int):
        self._o_dieu_kien.setCurrentIndex(chi_so)
        truong = (self.nhap_dt_min, self.nhap_pd_min, self.nhap_ed_min)[chi_so]
        truong.setFocus()

    def _hien_du_doan(self, kq: KetQuaDuDoan):
        self.bang_du_doan.dat_bang(kq.bang)
        self._kq_du_doan = kq
        self.bieu_do_csp_J.ve_csp_J(kq)
        self.bieu_do_ragone.ve_ragone(kq)
        de_xuat = kq.de_xuat
        ly_do = de_xuat["ly_do"]
        if "dong_mA" in de_xuat:
            ly_do = (f"I = {_hien_thi(de_xuat['dong_mA'])} mA; "
                     f"J = {_hien_thi(de_xuat['J'])} A/g. {ly_do}")
        if kq.mo_hinh_khoang is None:
            ly_do = "Không có mô hình có khoảng 95% nên không đưa ra đề xuất."
        self.de_xuat.setText(ly_do)
        _hien_canh_bao(self.canh_bao, kq.canh_bao)

    @Slot()
    def _xuat_du_doan(self):
        kq = self._kq_du_doan
        if kq is None:
            return
        tep, _ = QFileDialog.getSaveFileName(self, "Xuất dự đoán", "du_doan.xlsx", _XLSX)
        if tep:
            path = Path(tep)
            if not path.suffix:
                path = path.with_suffix(".xlsx")
            self._yeu_cau(lambda dv: dv.xuat_excel(kq, path), self._luu_png_du_doan)

    def _luu_png_du_doan(self, path: Path):
        self.bieu_do_csp_J.luu_png(path.with_name(f"{path.stem}_csp_J.png"))
        self.bieu_do_ragone.luu_png(path.with_name(f"{path.stem}_ragone.png"))
        QMessageBox.information(self, "Đã xuất dự đoán", f"Đã lưu bảng Excel và hai ảnh PNG tại:\n{path.parent}")

    @Slot()
    def _so_sanh(self):
        try:
            j = _so_don(self.nhap_J.text(), "mật độ dòng J")
        except ValueError as exc:
            self._loi_nhap(exc)
            return
        self._yeu_cau(lambda dv: dv.so_sanh_cung_J(KHOA_DU_DOAN, j), self._hien_so_sanh)

    def _hien_so_sanh(self, bang: pd.DataFrame):
        self.bang_so_sanh.dat_bang(bang)
        self.bieu_do_cot.ten_mo_hinh = self._mo_hinh[KHOA_DU_DOAN].ten_hien_thi
        self.bieu_do_cot.ve_cot_csp(bang)
        _hien_canh_bao(self.canh_bao_so_sanh, _canh_bao_bang(bang))

    @Slot()
    def _tai_tab_neu_can(self):
        if self._dang_tinh or KHOA_DU_DOAN not in self._mo_hinh:
            return
        tab = self.cac_tab.currentWidget()
        if tab is self._tab_ung_dung and self._can_tai_vung:
            self._yeu_cau(lambda dv: dv.bang_vung(KHOA_DU_DOAN), self._hien_bang_vung)
        elif tab is self._tab_ragone and self._can_tai_ragone:
            self._tinh_lai_ragone()

    @Slot()
    def _tinh_lai_ragone(self):
        def tinh(dv: DichVu):
            return dv.duong_ragone(KHOA_DU_DOAN), dv.ed_cung_pd(KHOA_DU_DOAN)

        self._yeu_cau(tinh, self._hien_ragone)

    def _hien_ragone(self, ket_qua):
        self._duong_ragone, ed_cung_pd = ket_qua
        self._can_tai_ragone = False
        self.bang_cung_pd.dat_bang(ed_cung_pd)
        self.bieu_do_ragone_8.ten_mo_hinh = self._mo_hinh[KHOA_DU_DOAN].ten_hien_thi
        self._ve_ragone_8()
        _hien_canh_bao(self.canh_bao_ragone, _canh_bao_bang(ed_cung_pd),
                       *(_canh_bao_bang(d) for d in self._duong_ragone.values()))

    @Slot()
    def _ve_ragone_8(self):
        if not self._duong_ragone:
            return
        chon = {r for r, o in self._loc_ragone.items() if o.isChecked()}
        self.bieu_do_ragone_8.ve_ragone_8(self._duong_ragone, self._so_lieu_do, chon,
                                          hien_do=self.hien_do_ragone.isChecked(),
                                          hien_dt=self.hien_dt_ragone.isChecked())

    def _chon_ragone(self, chon: bool):
        for o in self._loc_ragone.values():
            o.blockSignals(True)
            o.setChecked(chon)
            o.blockSignals(False)
        self._ve_ragone_8()

    @Slot()
    def _luu_ragone(self):
        tep, _ = QFileDialog.getSaveFileName(self, "Lưu ảnh Ragone", "ragone.png", "Ảnh PNG (*.png)")
        if tep:
            path = Path(tep)
            if not path.suffix:
                path = path.with_suffix(".png")
            try:
                self.bieu_do_ragone_8.luu_png(path)
            except OSError:
                self._hien_loi("Không lưu được ảnh", f"Không ghi được {path.name}. Kiểm tra quyền ghi thư mục.")
            else:
                self.statusBar().showMessage(f"Đã lưu {path}")

    def _hien_bang_vung(self, bang: pd.DataFrame):
        self.bang_vung.dat_bang(bang)
        self._cap_nhat_canh_bao_ung_dung()
        self._can_tai_vung = False

    def _cap_nhat_canh_bao_ung_dung(self):
        _hien_canh_bao(self.canh_bao_ung_dung, _canh_bao_bang(self.bang_vung.bang),
                       _canh_bao_bang(self.bang_truy_van.bang))

    def _chon_dt(self, toi_thieu: str, toi_da: str):
        self._loai_truy_van.button(0).setChecked(True)
        self._o_dieu_kien.setCurrentIndex(0)
        self.nhap_dt_min.setText(toi_thieu)
        self.nhap_dt_max.setText(toi_da)
        self._truy_van()

    @Slot()
    def _chon_phanh(self):
        self._chon_dt("", "10")

    @Slot()
    def _chon_du_phong(self):
        self._chon_dt("100", "")

    @Slot()
    def _truy_van(self):
        try:
            ratios = [ratio for ratio, o in self._loc_ung_dung.items() if o.isChecked()]
            if not ratios:
                raise ValueError("Hãy chọn ít nhất một điện cực.")
            loai = self._loai_truy_van.checkedId()
            if loai == 0:
                dt_min = _so_don(self.nhap_dt_min.text(), "Δt tối thiểu", tuy_chon=True)
                dt_max = _so_don(self.nhap_dt_max.text(), "Δt tối đa", tuy_chon=True)
                if dt_min is None and dt_max is None:
                    raise ValueError("Hãy nhập ít nhất một giới hạn thời gian xả Δt.")
                dieu_kien = {"dt_min": dt_min, "dt_max": dt_max}
            elif loai == 1:
                dieu_kien = {"pd_min": _so_don(self.nhap_pd_min.text(), "Pd tối thiểu")}
            else:
                dieu_kien = {"ed_min": _so_don(self.nhap_ed_min.text(), "Ed tối thiểu")}
        except ValueError as exc:
            self._loi_nhap(exc)
            return
        self._yeu_cau(lambda dv: dv.truy_van_ung_dung(KHOA_DU_DOAN, ratios=ratios, **dieu_kien),
                      self._hien_truy_van)

    def _hien_truy_van(self, bang: pd.DataFrame):
        self.bang_truy_van.dat_bang(bang)
        self._cap_nhat_canh_bao_ung_dung()

    def _nut_xuat_bang(self, khung: _KhungBang, ten: str) -> QPushButton:
        nut = QPushButton("Xuất bảng…")
        nut.clicked.connect(lambda: self._xuat_bang(khung.bang, ten))
        return nut

    def _xuat_bang(self, bang: pd.DataFrame, ten: str):
        tep, dinh_dang = QFileDialog.getSaveFileName(self, "Xuất bảng", f"{ten}.xlsx", f"{_XLSX};;{_CSV}")
        if tep:
            path = Path(tep)
            if not path.suffix:
                path = path.with_suffix(".csv" if dinh_dang == _CSV else ".xlsx")
            self._yeu_cau(lambda dv: dv.xuat_bang(bang, path), self._bao_da_xuat_bang)

    def _bao_da_xuat_bang(self, path: Path):
        QMessageBox.information(self, "Đã xuất bảng", f"Đã lưu bảng tại:\n{path}")

    @staticmethod
    def _mape(tt: ThongTinMoHinh, kb: str) -> str:
        so_lieu = tt.mape.get(kb, {})
        muc = []
        for cot in ("Csp", "Pd"):
            gia_tri = so_lieu.get(cot)
            ty_le = "—" if pd.isna(gia_tri) else f"{gia_tri:.1f}%".replace(".", ",")
            muc.append(f"{cot}: {ty_le}")
        return "; ".join(muc)

    def _bang_mo_hinh_html(self) -> str:
        """Bảng HTML: tính năng nào dùng mô hình nào, kèm MAPE kiểm tra lấy từ tệp best_*.json."""
        hang = []
        for tinh_nang, khoa in TINH_NANG_MO_HINH:
            tt = self._mo_hinh.get(khoa)
            if tt is None:
                hang.append(f"<tr><td>{escape(tinh_nang)}</td><td colspan='3'>không có mô hình</td></tr>")
                continue
            hang.append(
                f"<tr><td>{escape(tinh_nang)}</td><td><b>{escape(self._ten_ngan(khoa))}</b> "
                f"(best_{escape(khoa)})</td><td>{escape(self._mape(tt, 'KB1'))}</td>"
                f"<td>{escape(self._mape(tt, 'KB2'))}</td></tr>")
        return ("<table cellspacing='0' cellpadding='5' border='1' style='border-collapse:collapse;"
                "border-color:#c7d5e3'><tr style='background:#e3edf8'><th>Tính năng</th><th>Mô hình</th>"
                "<th>MAPE KB1 (nội suy)</th><th>MAPE KB2 (ngoại suy)</th></tr>" + "".join(hang) + "</table>")

    def _cap_nhat_huong_dan(self):
        gioi_han = "".join(f"<li>{escape(cau)}</li>" for cau in CAU_GIOI_HAN)
        self.huong_dan.setHtml(f"""
            <h2>Dùng GCD-Predict</h2>
            <p>Chọn điện cực, nhập dòng I (mA) hoặc mật độ dòng J (A/g), rồi bấm <b>Dự đoán</b>
            (hoặc Enter). Có thể tạo lưới trong miền đo, so sánh tám điện cực tại cùng J, xem
            <b>đường cong Ragone</b> của các điện cực hoặc tìm mức dòng theo điều kiện ứng dụng.</p>
            <h3>Mô hình được dùng</h3>
            <p>Không cần chọn mô hình: ứng dụng tự dùng mô hình phù hợp cho từng tính năng.
            Trong đề tài đã huấn luyện và so sánh nhiều mô hình (SVR, GP đa nhiệm, MLP, GPR và các mô hình
            sàng lọc); SVR có điểm tổng hợp tốt nhất nên dùng cho mọi giá trị dự đoán. GP đa nhiệm là mô hình
            có khoảng dự đoán nên chỉ dùng cho khoảng 95% và đề xuất mức đo tiếp theo.</p>
            {self._bang_mo_hinh_html()}
            <p>MAPE là sai số tuyệt đối phần trăm trung bình trên dữ liệu kiểm tra; thấp hơn là tốt hơn.
            Dấu — nghĩa là không có số liệu.</p>
            <h3>Đọc kết quả</h3>
            <ul><li><b>đã đo:</b> mức dòng khớp với số đo thật (cột "đã đo", chữ xanh lá).</li>
            <li><b>nội suy:</b> mức chưa đo nhưng nằm trong miền đo của điện cực.</li>
            <li><b>NGOẠI SUY:</b> nằm ngoài miền đo; sai số có thể lớn. Hàng đỏ nhạt là ngoại suy;
            hàng xám là dự đoán không hợp lệ.</li>
            <li>Trên đồ thị Csp–J, dải tím là khoảng 95% của GP đa nhiệm, đường tím nét đứt là giữa
            khoảng đó. Khoảng chưa được hiệu chỉnh: độ phủ thực tế có thể thấp hơn 95%.</li></ul>
            <h3>Đường cong Ragone</h3>
            <p>Tab <b>Đường cong Ragone</b> vẽ Ed theo Pd của các điện cực trên lưới mịn trong miền đo
            (không ngoại suy). Bật/tắt từng điện cực, số đo thật và các đường cùng thời gian xả Δt;
            bảng bên dưới cho Ed của mỗi điện cực tại cùng Pd. Ragone của riêng một điện cực tại các mức
            dòng bạn nhập nằm ở tab Dự đoán.</p>
            <h3>Công thức và đơn vị</h3>
            <ul><li>Ed (Wh/kg) = Csp (F/g) · 2,1² / 7,2.</li>
            <li>Pd (W/kg) = 1000 · J (A/g) · V̄ (V).</li>
            <li>Δt (s) = 3600 · Ed / Pd.</li>
            <li>I (mA) = 1000 · J (A/g) · m (g). Cùng I không nhất thiết là cùng J.</li></ul>
            <h3>Giới hạn sử dụng</h3><ul>{gioi_han}</ul>
            <p>Các ví dụ phanh tái sinh và nguồn dự phòng chỉ dùng để định hướng, không bảo đảm
            đáp ứng ứng dụng thực tế.</p>
        """)

    @Slot()
    def _thong_tin_mo_hinh(self):
        if not self._mo_hinh:
            return
        hop = QMessageBox(self)
        hop.setWindowTitle("Mô hình được dùng")
        hop.setIcon(QMessageBox.Icon.Information)
        hop.setTextFormat(Qt.TextFormat.RichText)
        hop.setText("<b>Ứng dụng tự chọn mô hình cho từng tính năng</b>")
        hop.setInformativeText(self._bang_mo_hinh_html() + "<p>" + "<br>".join(map(escape, CAU_GIOI_HAN)) + "</p>")
        chi_tiet = []
        for khoa in dict.fromkeys(k for _, k in TINH_NANG_MO_HINH):
            if (tt := self._mo_hinh.get(khoa)) is not None:
                chi_tiet.append(f"{tt.ten_hien_thi}\n  Cách tăng cường: {tt.cach} · Số mẫu ảo: {tt.n_ao} · "
                                f"σ lặp: {_hien_thi(tt.sigma_lap)}\n  Tham số: {tt.tham_so or '—'}")
        hop.setDetailedText("\n\n".join(chi_tiet))
        hop.exec()

    def closeEvent(self, event):
        if self._dang_tinh:
            lua_chon = QMessageBox.question(
                self, "Thoát GCD-Predict", "Đang tính, vẫn thoát?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if lua_chon != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
        self._dang_dong = True
        self._luong.quit()
        self._luong.wait(150)
        super().closeEvent(event)


def main():
    ung_dung = QApplication(sys.argv)
    ung_dung.setStyle("Fusion")
    ung_dung.setPalette(ung_dung.style().standardPalette())
    ung_dung.setApplicationName("GCD-Predict")
    cua_so = CuaSoChinh()
    cua_so.show()
    try:
        ma_thoat = ung_dung.exec()
    finally:
        # Tác vụ Python đang chạy không thể ngắt an toàn; giữ QThread sống qua lúc đóng cửa sổ.
        cua_so._luong.quit()
        cua_so._luong.wait()
    raise SystemExit(ma_thoat)


def tu_kiem() -> int:
    """Tự kiểm các mô hình và phụ thuộc Qt/QtAgg, không cần mở cửa sổ."""
    thu_muc = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path.cwd()
    bao_cao = ["Tự kiểm GCD-Predict", "Đã nạp PySide6 và Matplotlib QtAgg."]
    co_loi = False
    try:
        dv = DichVu()
        bao_cao.append(f"Thư mục mô hình: {dv.thu_muc_best}")
        cac_mo_hinh = dv.danh_sach_mo_hinh()
        bao_cao.append(f"Lỗi thông tin mô hình (loi_mo_hinh): {len(dv.loi_mo_hinh)}")
        bao_cao.extend(f"  - {loi}" for loi in dv.loi_mo_hinh)
        co_loi = bool(dv.loi_mo_hinh)
        if not cac_mo_hinh:
            bao_cao.append("LỖI: Không tìm thấy mô hình.")
            co_loi = True
        for tt in cac_mo_hinh:
            try:
                kq = dv.du_doan(tt.khoa, 0.1, [10, 30, 300], "mA")
                so_sanh = dv.so_sanh_cung_J(tt.khoa, 10)
                csp = "; ".join(f"{_hien_thi(i)} mA: {_hien_thi(c)} F/g"
                                for i, c in zip(kq.bang["I_mA"], kq.bang["Csp"]))
            except Exception as exc:
                co_loi = True
                bao_cao.extend((f"{tt.khoa}: LỖI", _truy_vet(exc)))
            else:
                bao_cao.append(f"{tt.khoa}: OK | Csp (r = 0,1): {csp} | So sánh: {len(so_sanh)} hàng")
        if cac_mo_hinh:
            try:
                kq = dv.du_doan_tu_dong(0.1, [10, 30, 300], "mA")
                khoang = "có" if "Csp_L95" in kq.bang else "không"
            except Exception as exc:
                co_loi = True
                bao_cao.extend(("tự chọn mô hình: LỖI", _truy_vet(exc)))
            else:
                bao_cao.append(f"tự chọn mô hình: OK | khoảng 95%: {khoang} | đề xuất: {kq.de_xuat.get('ly_do')}")
    except Exception as exc:
        co_loi = True
        bao_cao.extend(("LỖI: Không khởi tạo được dịch vụ.", _truy_vet(exc)))
    (thu_muc / "tu_kiem.txt").write_text("\n".join(bao_cao) + "\n", encoding="utf-8")
    return int(co_loi)
