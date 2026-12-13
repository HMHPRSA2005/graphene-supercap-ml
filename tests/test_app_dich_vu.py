"""Kiểm thử các thao tác của GCD-Predict trên best và số đo thật."""
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd
import pytest

from app.dich_vu import CAU_GIOI_HAN, KHOA_MO_HINH, TEN_COT, DichVu
from ml import vung_ung_dung


@pytest.fixture(scope="module")
def dich_vu():
    best = Path(__file__).resolve().parents[1] / "ket_qua" / "giai_doan_2_moi" / "best"
    return DichVu(best)


def test_du_doan_mA_va_A_g_tuong_duong(dich_vu):
    dc = next(d for d in dich_vu.danh_sach_dien_cuc() if d.ratio == 0.1)
    m_g = dc.khoi_luong_mg / 1000
    j = np.array([100.0, 6.0, 30.0])
    theo_j = dich_vu.du_doan("chung", dc.ratio, j, "A/g").bang
    theo_i = dich_vu.du_doan("chung", dc.ratio, 1000 * j * m_g, "mA").bang
    pd.testing.assert_frame_equal(theo_i, theo_j)
    assert theo_j.J.is_monotonic_increasing


def test_sau_muc_do_co_nhan_va_so_lieu_that(dich_vu, bang):
    du_doan = dich_vu.du_doan("chung", 0.1, [10, 20, 50, 80, 100, 200]).bang
    do = bang.loc[bang.ratio.eq(0.1)]
    assert du_doan.vi_tri.tolist() == ["đã đo"] * 6
    np.testing.assert_allclose(du_doan.J, do.J)
    for cot in ("Csp", "Ed", "Pd"):
        np.testing.assert_allclose(du_doan[f"{cot}_do"], do[cot])


def test_luoi_mac_dinh_ket_hop_muc_do_va_noi_suy(dich_vu):
    kq = dich_vu.du_doan("chung", 0.1, None)
    assert len(kq.bang) == 104  # 100 điểm lưới và 6 mức đo, hai đầu mút trùng nhau.
    assert kq.bang.J.is_monotonic_increasing
    assert kq.bang.vi_tri.value_counts().to_dict() == {"nội suy": 98, "đã đo": 6}
    assert kq.bang.loc[kq.bang.vi_tri.eq("nội suy"), "Csp_do"].isna().all()


def test_ngoai_suy_co_canh_bao_mape(dich_vu):
    dc = next(d for d in dich_vu.danh_sach_dien_cuc() if d.ratio == 0.1)
    kq = dich_vu.du_doan("chung", dc.ratio, [dc.J_max * 1.5], "A/g")
    assert kq.bang.vi_tri.tolist() == ["NGOẠI SUY"]
    assert kq.bang.Csp_do.isna().all()
    assert any("NGOẠI SUY" in s and "MAPE" in s and "KB2" in s and "59,3%" in s for s in kq.canh_bao)


def test_canh_bao_khoang_ngoai_mien_do_neu_ten_mo_hinh(dich_vu):
    kq = dich_vu.du_doan("co_khoang", 0.1, [300])
    assert kq.bang.vi_tri.tolist() == ["NGOẠI SUY"]
    assert "Csp_L95" in kq.bang
    assert ("Khoảng 95% ở hàng NGOẠI SUY là khoảng dự đoán của mô hình GP đa nhiệm, "
            "chưa được kiểm chứng ngoài miền đo.") in kq.canh_bao
    assert not any("GPR" in s for s in kq.canh_bao)


def test_chi_mo_hinh_co_khoang_co_cac_bien_du_doan_va_de_xuat(dich_vu):
    svr = dich_vu.du_doan("chung", 0.1, [10, 30, 100])
    gp = dich_vu.du_doan("co_khoang", 0.1, [10, 30, 100])
    assert svr.mo_hinh.mo_hinh.lower() == "svr"
    assert gp.mo_hinh.mo_hinh == "gp_da_nhiem"
    assert gp.mo_hinh.ten_hien_thi == "Có khoảng tin cậy 95% — GP đa nhiệm (best_co_khoang)"
    assert gp.mo_hinh.ho_tro_khoang and not svr.mo_hinh.ho_tro_khoang
    assert not any(c.endswith(("_L95", "_U95")) for c in svr.bang)
    assert {c for c in gp.bang if c.endswith(("_L95", "_U95"))} == {
        f"{c}_{b}" for c in ("Csp", "Vbar", "Ed", "Pd") for b in ("L95", "U95")
    }
    for c in ("Csp", "Vbar", "Ed", "Pd"):
        assert gp.bang[c].between(gp.bang[f"{c}_L95"], gp.bang[f"{c}_U95"]).all()
    assert "ly_do" in svr.de_xuat and "dong_mA" not in svr.de_xuat
    assert "ly_do" in gp.de_xuat
    assert gp.de_xuat["dong_mA"] in set(range(10, 201, 10)) - {10, 20, 50, 80, 100, 200}


def test_du_doan_thoa_cong_thuc_vat_ly(dich_vu):
    b = dich_vu.du_doan("chung", 0.1, [10, 30, 70, 300]).bang
    np.testing.assert_allclose(b.Ed, b.Csp * 2.1**2 / 7.2)
    np.testing.assert_allclose(b.Pd, 1000 * b.J * b.Vbar)
    np.testing.assert_allclose(b["dt"], 3600 * b.Ed / b.Pd)


def test_so_sanh_8_dien_cuc_chi_xep_hang_trong_mien_va_hop_le(dich_vu):
    cac_dien_cuc = dich_vu.danh_sach_dien_cuc()
    moc = [d.J_min for d in cac_dien_cuc]
    b = dich_vu.so_sanh_cung_J("chung", (min(moc) + max(moc)) / 2)
    assert b.ratio.tolist() == sorted(d.ratio for d in cac_dien_cuc)
    assert len(b) == 8
    gia_tri = b[["I_mA", "Csp", "Vbar", "Ed", "Pd", "dt"]].to_numpy()
    assert pd.api.types.is_bool_dtype(b.khong_hop_le)
    np.testing.assert_array_equal(b.khong_hop_le, ~np.all(np.isfinite(gia_tri) & (gia_tri > 0), axis=1))
    ngoai_suy = b.vi_tri.eq("NGOẠI SUY")
    assert ngoai_suy.any() and not ngoai_suy.all()
    assert any("NGOẠI SUY" in s and "MAPE kiểm tra KB2" in s and "59,3%" in s for s in b.attrs["canh_bao"])
    hop_le = ~ngoai_suy & ~b.khong_hop_le
    assert hop_le.any() and not hop_le.all()
    for cot in ("Csp", "Pd"):
        hang = f"hang_{cot}"
        assert b.loc[~hop_le, hang].isna().all()
        assert b.loc[hop_le, hang].notna().all()
        theo_gia_tri = b.loc[hop_le].sort_values(cot, ascending=False)
        assert theo_gia_tri[hang].iloc[0] == 1
        assert theo_gia_tri[hang].is_monotonic_increasing


@pytest.mark.parametrize(("dieu_kien", "loi"), [
    ({"dt_max": 10, "pd_min": 2000}, "Chỉ chọn một loại điều kiện"),
    ({"ed_min": 0}, "Ed tối thiểu"),
    ({"dt_max": -1}, "Δt tối đa"),
    ({"pd_min": float("inf")}, "Pd tối thiểu"),
    ({"dt_min": 100, "dt_max": 10}, "không được lớn hơn"),
])
def test_tu_choi_dieu_kien_ung_dung_sai(dich_vu, dieu_kien, loi):
    with pytest.raises(ValueError, match=loi):
        dich_vu.truy_van_ung_dung("chung", **dieu_kien)


@pytest.mark.parametrize(("ratio", "muc", "don_vi"), [
    (0.1, [], "mA"), (0.1, [0.0], "mA"), (0.1, [float("nan")], "A/g"),
    (0.123, [10], "mA"), (0.1, [10], "A"),
])
def test_tu_choi_dau_vao_du_doan_sai(dich_vu, ratio, muc, don_vi):
    with pytest.raises(ValueError):
        dich_vu.du_doan("chung", ratio, muc, don_vi)


def test_danh_sach_best_va_thong_bao_thieu_mo_hinh(dich_vu, tmp_path):
    assert tuple(tt.khoa for tt in dich_vu.danh_sach_mo_hinh()) == KHOA_MO_HINH
    rong = DichVu(tmp_path)
    assert rong.danh_sach_mo_hinh() == []
    with pytest.raises(ValueError, match="Thiếu tệp mô hình best_chung.joblib, best_chung.json"):
        rong.du_doan("chung", 0.1, [10])


def test_danh_sach_bo_qua_json_hong_va_thieu_khoa(dich_vu, tmp_path):
    cac_json = {
        "best_chung": "{JSON hỏng",
        "best_co_khoang": "{}",
        "best_KB1": (dich_vu.thu_muc_best / "best_KB1.json").read_text(encoding="utf-8"),
    }
    for ten, noi_dung in cac_json.items():
        copyfile(dich_vu.thu_muc_best / f"{ten}.joblib", tmp_path / f"{ten}.joblib")
        (tmp_path / f"{ten}.json").write_text(noi_dung, encoding="utf-8")
    dv = DichVu(tmp_path)
    assert [tt.khoa for tt in dv.danh_sach_mo_hinh()] == ["KB1"]
    assert len(dv.loi_mo_hinh) == 2
    assert any("best_chung.json" in s and "JSON UTF-8 hợp lệ" in s for s in dv.loi_mo_hinh)
    assert any("best_co_khoang.json" in s and "thiếu khóa" in s and "cau_hinh" in s for s in dv.loi_mo_hinh)
    (tmp_path / "best_chung.json").unlink()
    dv.danh_sach_mo_hinh()
    assert len(dv.loi_mo_hinh) == 1


@pytest.mark.parametrize(("ten_lenh", "tham_so"), [
    ("so_sanh_cung_J", {"J": 10}),
    ("duong_ragone", {}),
    ("ed_cung_pd", {}),
    ("bang_vung", {}),
    ("truy_van_ung_dung", {"dt_max": 10}),
])
def test_canh_bao_khop_lai_duoc_tra_o_lenh_nap_best_dau_tien(dich_vu, tmp_path, ten_lenh, tham_so):
    ten = "best_co_khoang"
    copyfile(dich_vu.thu_muc_best / f"{ten}.joblib", tmp_path / f"{ten}.joblib")
    thong_tin = json.loads((dich_vu.thu_muc_best / f"{ten}.json").read_text(encoding="utf-8"))
    thong_tin["phien_ban"]["numpy"] = "phiên bản khác"
    (tmp_path / f"{ten}.json").write_text(json.dumps(thong_tin), encoding="utf-8")
    lenh = getattr(DichVu(tmp_path), ten_lenh)

    def canh_bao_ket_qua(ket_qua):
        return [b.attrs["canh_bao"] for b in (ket_qua.values() if isinstance(ket_qua, dict) else [ket_qua])]

    dau = lenh("co_khoang", **tham_so)
    sau = lenh("co_khoang", **tham_so)
    for canh_bao in canh_bao_ket_qua(dau):
        assert any("Không nạp pickle best_co_khoang.joblib" in s and "khớp lại" in s for s in canh_bao)
    for canh_bao in canh_bao_ket_qua(sau):
        assert isinstance(canh_bao, list)
        assert not any("Không nạp pickle best_co_khoang.joblib" in s for s in canh_bao)


def test_truy_van_va_ragone_nam_trong_mien_do(dich_vu, tmp_path):
    ragone = dich_vu.duong_ragone("chung")
    for dc in dich_vu.danh_sach_dien_cuc():
        assert len(ragone[dc.ratio]) == 2001
        assert ragone[dc.ratio].J.iloc[[0, -1]].tolist() == pytest.approx([dc.J_min, dc.J_max])
    truy_van = dich_vu.truy_van_ung_dung("chung", dt_max=10, ratios=[0.025])
    assert truy_van.ratio.tolist() == [0.025]
    assert "," in truy_van["J (A/g)"].iloc[0]
    assert "," in truy_van["I (mA)"].iloc[0]
    assert all("." not in truy_van[cot].iloc[0] for cot in ("J (A/g)", "I (mA)"))
    assert pd.api.types.is_float_dtype(truy_van["dt* (s)"])
    assert 0 < truy_van["dt* (s)"].iloc[0] <= 10
    d = ragone[0.025]
    assert truy_van["Ed* (Wh/kg)"].iloc[0] == pytest.approx(d.loc[d["dt"].le(10), "Ed"].max())
    csv = dich_vu.xuat_bang(truy_van, tmp_path / "truy_van.csv")
    xlsx = dich_vu.xuat_bang(truy_van, tmp_path / "truy_van.xlsx")
    for b in (pd.read_csv(csv), pd.read_excel(xlsx, sheet_name="bang")):
        assert "Δt* (s)" in b and "dt* (s)" not in b


def test_xuat_excel_co_bon_sheet_va_gioi_han(dich_vu, tmp_path):
    kq = dich_vu.du_doan("chung", 0.1, [30, 10])
    tep = tmp_path / "du_doan.xlsx"
    assert dich_vu.xuat_excel(kq, tep) == tep
    with pd.ExcelFile(tep) as excel:
        assert excel.sheet_names == ["du_doan", "thong_tin", "de_xuat", "so_lieu_do"]
        du_doan = pd.read_excel(excel, sheet_name="du_doan")
        assert du_doan[TEN_COT["Csp"]].tolist() == pytest.approx(kq.bang.Csp.tolist())
        assert du_doan[TEN_COT["I_mA"]].tolist() == pytest.approx([10, 30])
        assert len(pd.read_excel(excel, sheet_name="so_lieu_do")) == 6
        assert set(CAU_GIOI_HAN) <= set(pd.read_excel(excel, sheet_name="thong_tin")["Giá trị"])
        assert "Lý do" in pd.read_excel(excel, sheet_name="de_xuat")


def test_xuat_bang_vung_ghi_dung_don_vi_pd(dich_vu, tmp_path):
    bang_vung = dich_vu.bang_vung("chung")
    csv = dich_vu.xuat_bang(bang_vung, tmp_path / "vung.csv")
    xlsx = dich_vu.xuat_bang(bang_vung, tmp_path / "vung.xlsx")
    assert csv.read_bytes().startswith(b"\xef\xbb\xbf")
    for b in (pd.read_csv(csv), pd.read_excel(xlsx, sheet_name="bang")):
        assert len(b) == len(bang_vung)
        assert "Pd (kW/kg)" in b and "Pd (W/kg)" not in b
    assert all(c in csv.read_text(encoding="utf-8-sig") for c in CAU_GIOI_HAN)


@pytest.mark.parametrize(("lenh", "ten"), [
    ("xuat_excel", "du_doan.xlsx"),
    ("xuat_bang", "so_lieu.xlsx"),
    ("xuat_bang", "so_lieu.csv"),
])
def test_xuat_tep_khong_ghi_duoc_bao_loi_tieng_viet(dich_vu, tmp_path, lenh, ten):
    tep = tmp_path / ten
    tep.mkdir()  # Đích là thư mục nên không thể mở như một tệp.
    du_lieu = dich_vu.du_doan("chung", 0.1, [10]) if lenh == "xuat_excel" else dich_vu.so_lieu_do()
    with pytest.raises(ValueError) as loi:
        getattr(dich_vu, lenh)(du_lieu, tep)
    assert str(loi.value) == (
        f"Không ghi được {ten}: tệp đang mở trong chương trình khác hoặc không có quyền ghi. "
        "Đóng tệp rồi thử lại."
    )


def test_canh_bao_bo_nhac_nho_nang_cap_cua_torch():
    import warnings

    from app.dich_vu import _thong_diep

    with warnings.catch_warnings(record=True) as ghi:
        warnings.simplefilter("always")
        warnings.warn("`torch.jit.script` is deprecated.", FutureWarning)
        warnings.warn("Sparse invariant checks are implicitly disabled.", UserWarning)
        warnings.warn("TypedStorage is deprecated.", UserWarning)
        warnings.warn("Khớp lại mô hình.", UserWarning)
        warnings.warn("A not p.d., added jitter of 1.0e-08 to the diagonal", UserWarning)
    thong_diep = _thong_diep(ghi)
    assert thong_diep[0] == "Khớp lại mô hình."
    assert len(thong_diep) == 2 and "gần suy biến" in thong_diep[1]


def test_gp_da_nhiem_luoi_lon_khop_luoi_nho(dich_vu):
    # Lưới Ragone 2001 điểm từng bị gpytorch giải bằng CG và cho Csp lệch hàng chục phần trăm.
    dc = next(d for d in dich_vu.danh_sach_dien_cuc() if d.ratio == 0.1)
    mo_hinh = dich_vu._nap("co_khoang")[0]
    lon = vung_ung_dung.du_doan_mien_do(mo_hinh, dich_vu._so_lieu, 0.1)
    nho = dich_vu.du_doan("co_khoang", 0.1, [dc.J_min, dc.J_max], "A/g").bang
    assert len(lon) > 1000
    np.testing.assert_allclose(lon.Csp.iloc[[0, -1]], nho.Csp, rtol=1e-3)


def test_du_doan_tu_dong_lay_gia_tri_svr_va_khoang_gp(dich_vu):
    muc = [10, 30, 300]
    tu_dong = dich_vu.du_doan_tu_dong(0.1, muc)
    svr = dich_vu.du_doan("chung", 0.1, muc)
    gp = dich_vu.du_doan("co_khoang", 0.1, muc)
    assert tu_dong.mo_hinh.khoa == "chung" and tu_dong.mo_hinh_khoang.khoa == "co_khoang"
    assert tu_dong.bang["Csp"].tolist() == svr.bang["Csp"].tolist()
    assert tu_dong.bang["Csp_L95"].tolist() == gp.bang["Csp_L95"].tolist()
    assert list(tu_dong.bang.columns[3:6]) == ["Csp", "Csp_L95", "Csp_U95"]
    assert tu_dong.de_xuat == gp.de_xuat and "dong_mA" in tu_dong.de_xuat
    assert sum(s.startswith("NGOẠI SUY:") for s in tu_dong.canh_bao) == 1
