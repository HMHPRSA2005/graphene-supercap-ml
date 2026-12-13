"""Kiểm tra giao diện với bộ mô hình đã đóng gói ở giai đoạn 2."""
import os
from pathlib import Path
from time import monotonic, sleep

import pytest


def test_doi_dien_cuc_va_co_gian_bang(monkeypatch):
    best = Path("ket_qua/giai_doan_2_gon/best")
    if not (best / "best_chung.joblib").is_file():
        pytest.skip("Chưa có mô hình giai đoạn 2")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    if "WINDIR" in os.environ:
        monkeypatch.setenv("QT_QPA_FONTDIR", str(Path(os.environ["WINDIR"]) / "Fonts"))
    monkeypatch.setenv("GCD_BEST_DIR", str(best.resolve()))
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QEvent
    from app.cua_so import QApplication, CuaSoChinh

    ung_dung = QApplication.instance() or QApplication([])
    ung_dung.setStyle("Fusion")
    ung_dung.setPalette(ung_dung.style().standardPalette())
    loi = []
    monkeypatch.setattr(CuaSoChinh, "_hien_loi", lambda self, *args: loi.append(args))
    cua_so = CuaSoChinh()

    def cho(giay):
        # QTest.qWait giữ GIL khi ngủ nên luồng nền (nạp torch cho GP) gần như đứng; ngủ bằng Python.
        han = monotonic() + giay
        while monotonic() < han:
            ung_dung.processEvents()
            sleep(0.02)

    def doi_xong():
        han = monotonic() + 120
        while cua_so._dang_tinh and monotonic() < han:
            cho(0.02)
        cho(0.05)
        assert not cua_so._dang_tinh and not loi, loi

    try:
        cua_so.show()
        doi_xong()
        for hop in (cua_so.chon_dien_cuc, cua_so.loc_so_do):
            assert hop.count() >= 8
            assert hop.width() >= max(hop.fontMetrics().horizontalAdvance(hop.itemText(i))
                                      for i in range(hop.count())) + 24
        dong = "10; 20; 50; 80; 100; 200"
        cua_so.nhap_danh_sach.setPlainText(dong)
        cua_so.nut_du_doan.click()
        doi_xong()
        bang = cua_so.bang_du_doan.bang_nhin
        assert bang.model().rowCount() == 6
        # Tự chọn mô hình: giá trị từ best_chung, khoảng 95% và đề xuất từ best_co_khoang.
        kq = cua_so._kq_du_doan
        assert kq.mo_hinh.khoa == "chung" and kq.mo_hinh_khoang.khoa == "co_khoang"
        assert {"Csp_L95", "Csp_U95"} <= set(kq.bang.columns)
        assert "mA" in cua_so.de_xuat.text()
        assert not hasattr(cua_so, "chon_mo_hinh")
        do_rong = []
        for rong, cao in [(1280, 800), (1920, 1032), (1280, 800)]:
            cua_so.resize(rong, cao)
            cho(0.001 * 100)
            do_rong.append(bang.horizontalHeader().length())
            assert do_rong[-1] >= bang.viewport().width()
            if bang.horizontalScrollBar().isVisible():
                assert bang.horizontalScrollBar().maximum() > 0
            else:
                assert do_rong[-1] == bang.viewport().width()
            for i in range(bang.model().columnCount()):
                if not bang.isColumnHidden(i):
                    assert bang.columnWidth(i) >= bang.sizeHintForColumn(i)
        assert do_rong[0] == do_rong[2] < do_rong[1]
        kq = cua_so._kq_du_doan
        truc = cua_so.bieu_do_csp_J.hinh.axes[0]
        co_goc = truc.title.get_fontsize()
        for muc, co in [(1, 19), (2, 23), (0, 15)]:
            cua_so.phong_to.setCurrentIndex(muc)
            cho(0.001 * 200)
            assert cua_so._kq_du_doan is kq
            assert bang.font().pixelSize() == co
            assert bang.rowHeight(0) >= 2 * co
            assert truc.title.get_fontsize() == pytest.approx(co_goc * co / 15)
            hop = cua_so.chon_dien_cuc
            assert hop.width() >= max(hop.fontMetrics().horizontalAdvance(hop.itemText(i))
                                      for i in range(hop.count())) + 24
            for i in range(bang.model().columnCount()):
                if not bang.isColumnHidden(i):
                    assert bang.columnWidth(i) >= bang.sizeHintForColumn(i)
        cua_so.chon_dien_cuc.setCurrentIndex(cua_so.chon_dien_cuc.findData(1.0))
        assert cua_so.bang_du_doan.bang.empty
        assert not cua_so.nut_xuat_excel.isEnabled()
        assert cua_so.nhap_danh_sach.toPlainText() == dong
        cua_so.nhap_danh_sach.setPlainText("300")
        cua_so.nut_du_doan.click()
        doi_xong()
        assert cua_so.canh_bao.objectName() == "canhBao"
        cua_so.cac_tab.setCurrentIndex(cua_so.cac_tab.indexOf(cua_so.loc_so_do.parentWidget()))
        cua_so.loc_so_do.setCurrentIndex(cua_so.loc_so_do.findData(0.1))
        assert len(cua_so.bang_so_do.bang) == 6
        cua_so.cac_tab.setCurrentIndex(1)
        cua_so.nhap_J.setText("10")
        cua_so.nut_so_sanh.click()
        doi_xong()
        assert len(cua_so.bang_so_sanh.bang) == 8
        # Tab Ragone tự tính khi mở; ô đánh dấu lọc điện cực mà không tính lại.
        cua_so.cac_tab.setCurrentWidget(cua_so._tab_ragone)
        doi_xong()
        ve = cua_so.bieu_do_ragone_8
        assert len(cua_so._duong_ragone) == 8 and not cua_so.bang_cung_pd.bang.empty
        assert len(ve.hinh.axes[0].get_lines()) >= 8
        cua_so.nut_bo_chon.click()
        cua_so._loc_ragone[0.1].setChecked(True)
        assert not cua_so._dang_tinh
        assert ve.hinh.axes[0].get_title() == "Ragone của 1 điện cực trong miền đo"
        cua_so.nut_chon_het.click()
        for muc in (0, 1, 2):
            cua_so.phong_to.setCurrentIndex(muc)
            cho(0.25)
            ve.draw()
            truc = ve.hinh.axes[0]
            khung = truc.get_legend().get_window_extent()
            # Chú thích nằm bên phải khung trục và không bị cắt khỏi hình.
            assert truc.get_window_extent().x1 <= khung.x0 < khung.x1 <= ve.hinh.bbox.x1
    finally:
        cua_so._luong.quit()
        cua_so._luong.wait()
        cua_so.close()
        cua_so.deleteLater()
        ung_dung.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        ung_dung.processEvents()
