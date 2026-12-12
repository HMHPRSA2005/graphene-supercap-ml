import json

import pandas as pd
import pytest

from ml import rut_gon


def test_rut_gon_loc_dung_mo_hinh_va_giu_nguyen_gia_tri(tmp_path):
    nguon, dich = tmp_path / "nguon", tmp_path / "dich"
    (nguon / "gcdsim").mkdir(parents=True)
    (nguon / "gcdsim" / "do_nhay.csv").write_text("a\n1\n", encoding="utf-8")
    (nguon / "ket_qua_kb1_kb4.csv").write_text(
        "nhom,kb,mo_hinh,k,Csp\n"
        "chinh,KB1,svr,,1.50\n"
        "chinh,KB1,ridge,,2\n"
        "kb3,KB3,mlp,2,3.0\n"
        "kb4,KB4,tb_theo_muc,,4\n", encoding="utf-8")
    tk = rut_gon.rut_gon(nguon, dich)
    assert tk["ket_qua_kb1_kb4.csv"] == {"truoc": 4, "sau": 3}
    b = pd.read_csv(dich / "ket_qua_kb1_kb4.csv", dtype=str, keep_default_na=False)
    assert list(b.mo_hinh) == ["svr", "mlp", "tb_theo_muc"]
    # Giá trị giữ nguyên dạng chuỗi: số nguyên không thành "2.0", chuỗi rỗng không thành NaN.
    assert list(b.k) == ["", "2", ""] and list(b.Csp) == ["1.50", "3.0", "4"]
    assert (dich / "gcdsim" / "do_nhay.csv").is_file()
    assert rut_gon.doc_danh_sach(dich) == [*rut_gon.MO_HINH_GON, *rut_gon.DOI_CHUNG]
    assert rut_gon.doc_danh_sach(nguon) is None
    assert json.loads((dich / rut_gon.TEP_DANH_DAU).read_text(encoding="utf-8"))["mo_hinh"] == list(rut_gon.MO_HINH_GON)


def test_rut_gon_tu_choi_ghi_vao_thu_muc_co_du_lieu(tmp_path):
    nguon, dich = tmp_path / "nguon", tmp_path / "dich"
    nguon.mkdir()
    (nguon / "ket_qua_kb1_kb4.csv").write_text("mo_hinh\nsvr\n", encoding="utf-8")
    dich.mkdir()
    (dich / "cu.txt").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError):
        rut_gon.rut_gon(nguon, dich)
