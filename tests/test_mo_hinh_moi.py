"""Kiểm tra khớp, dự đoán và lưu/nạp trên các lần chia số đo thật."""
import io
from unittest.mock import MagicMock

import joblib
import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from ml.cau_hinh import liet_ke_don_vi
from ml.du_lieu import chia_kb1, chia_kb2
from ml.giao_dien import COT_DU_DOAN
from ml.mo_hinh_moi import chuan_bi_tabpfn, duong_dan_tabpfn
from ml.mo_hinh_nen import MoHinhDangHam
from ml.tang_cuong import CauHinhTangCuong, tao_tap_hoc
from ml.thuc_nghiem import tao_mo_hinh_theo_ten


@pytest.mark.parametrize("ten,co_khoang", [
    ("gpr_lai", True), ("gp_da_nhiem", True), ("tabpfn", True), ("tabm", False),
])
def test_fit_du_doan_tat_dinh_va_joblib(bang, tmp_path, ten, co_khoang):
    if ten == "tabpfn" and not duong_dan_tabpfn().is_file():
        pytest.skip("Chưa có checkpoint TabPFN v2 trên máy kiểm thử")
    tham_so = {"so_buoc": 32, "d_block": 16, "batch": 8} if ten == "tabm" else None
    sai_so = 1e-6 if ten == "tabpfn" else 1e-9
    cac_lan = [
        (chia_kb1(bang)[0], CauHinhTangCuong(cach="C", n_ao=2)),
        (chia_kb2(bang)[0], CauHinhTangCuong(cach="A")),
    ]
    with threadpool_limits(limits=1):
        for i, (lan, cfg) in enumerate(cac_lan):
            that_hoc, kiem_tra = bang.loc[lan.hoc], bang.loc[lan.kiem_tra]
            hoc = tao_tap_hoc(that_hoc, cfg, seed=7)
            mh = tao_mo_hinh_theo_ten(ten, tham_so, seed=7).fit(hoc, that_hoc)
            dd = mh.predict(kiem_tra)
            assert mh.so_hang_hoc_ == len(hoc)
            assert mh.ho_tro_khoang == co_khoang
            assert list(dd.columns) == COT_DU_DOAN
            assert dd.index.equals(kiem_tra.index)
            y, sd = dd.iloc[:, :2].to_numpy(), dd.iloc[:, 2:].to_numpy()
            assert (np.isfinite(y) & (y > 0)).all()
            if co_khoang:
                assert (np.isfinite(sd) & (sd >= 0)).all()
            else:
                assert np.isnan(sd).all()
            lap = tao_mo_hinh_theo_ten(ten, tham_so, seed=7).fit(hoc, that_hoc)
            np.testing.assert_allclose(lap.predict(kiem_tra), dd, atol=sai_so, rtol=0)
            if i == 0:
                tep = tmp_path / f"{ten}.joblib"
                joblib.dump(mh, tep)
                if ten == "tabpfn":
                    assert tep.stat().st_size < 1_000_000  # không lưu trọng số checkpoint
                np.testing.assert_allclose(joblib.load(tep).predict(kiem_tra), dd, atol=sai_so, rtol=0)


def test_gp_da_nhiem_tu_choi_ma_hoa_ti_le():
    with pytest.raises(ValueError, match="chỉ hỗ trợ onehot"):
        tao_mo_hinh_theo_ten("gp_da_nhiem", kieu_ma_hoa="ti_le")


def test_gpr_lai_sua_sai_so_nen_tai_diem_that(bang):
    lan = chia_kb2(bang, bo_ti_le=(0.075,))[0]
    that = bang.loc[lan.hoc]
    hoc = tao_tap_hoc(that, CauHinhTangCuong(cach="A"), seed=0)
    with threadpool_limits(limits=1):
        cot = ["Csp_hat", "Vbar_hat"]
        nen = MoHinhDangHam("auto").fit(that, that).predict(that)
        nen_y = nen[cot].to_numpy()
        # Chuẩn bị bài toán phần dư riêng cho GPR thông thường:
        # log(y / nền) phải bằng log(y) - log(nền).
        phan_du = hoc.copy()
        phan_du[["Csp", "Vbar"]] = hoc[["Csp", "Vbar"]].to_numpy() / nen_y
        gp = tao_mo_hinh_theo_ten("gpr").fit(phan_du, that)
        kich_thuoc_hieu_chinh = gp.predict(that)[cot].to_numpy()
        mh = tao_mo_hinh_theo_ten("gpr_lai").fit(hoc, that)
        dd = mh.predict(that)
    y = np.log(that[["Csp", "Vbar"]].to_numpy())
    loi_nen = np.abs(y - np.log(nen[["Csp_hat", "Vbar_hat"]].to_numpy())).mean(axis=0)
    loi_lai = np.abs(y - np.log(dd[["Csp_hat", "Vbar_hat"]].to_numpy())).mean(axis=0)
    assert (loi_lai < loi_nen).all()
    np.testing.assert_allclose(dd[cot], nen_y * kich_thuoc_hieu_chinh, rtol=1e-3, atol=0)
    cot_sd = ["logCsp_sd", "logVbar_sd"]
    np.testing.assert_allclose(dd[cot_sd], gp.predict(that)[cot_sd].to_numpy(), rtol=1e-3, atol=0)
    x_that = mh.bo_ma_hoa_.transform(that)
    sd_return_std = np.column_stack([g.predict(x_that, return_std=True)[1] for g in mh.gp_])
    np.testing.assert_allclose(dd[cot_sd], sd_return_std, rtol=1e-12, atol=0)
    assert mh.predict(bang.loc[bang.ratio == 0.075]).isna().all().all()


@pytest.mark.parametrize("ten_tep,loi", [
    ("tabpfn-v3.5-regressor.ckpt", "Tên tệp chỉ đến phiên bản khác v2"),
    ("tabpfn-v2-regressor.ckpt", "Không dùng được checkpoint TabPFN v2"),
])
def test_tabpfn_bao_loi_checkpoint(bang, tmp_path, monkeypatch, ten_tep, loi):
    tep = tmp_path / ten_tep
    tep.write_bytes(b"day khong phai checkpoint")
    monkeypatch.setenv("GCD_TABPFN_CKPT", str(tep))
    that = bang.loc[chia_kb1(bang)[0].hoc]
    with pytest.raises(RuntimeError, match=loi):
        tao_mo_hinh_theo_ten("tabpfn").fit(that, that)


def test_nhom_moi_du_329_don_vi(bang):
    don_vi = liet_ke_don_vi(bang, nhom="moi")
    cau_hinh_moi_fold = {}
    for d in don_vi:
        lan = d["lan_chia"]
        cfg = d["cau_hinh_tc"]
        cau_hinh_moi_fold.setdefault((lan.kb, lan.ma), set()).add((d["ten"], cfg.cach, cfg.n_ao))
        assert cfg.sigma_lap == 0.03
        assert d["seeds"] == list(range(10))
    assert len(don_vi) == 47 * 7 == 329
    assert len(cau_hinh_moi_fold) == 47
    assert all(cac_cfg == {("gpr_lai", "A", 0), ("gpr_lai", "C", 100),
                           ("gp_da_nhiem", "A", 0), ("tabpfn", "A", 0), ("tabpfn", "C", 10),
                           ("tabm", "C", 100), ("tabm", "C", 1000)}
               for cac_cfg in cau_hinh_moi_fold.values())


def test_gp_da_nhiem_sd_gom_nhieu(bang):
    import torch

    lan = chia_kb1(bang)[0]
    that_hoc, kiem_tra = bang.loc[lan.hoc], bang.loc[lan.kiem_tra]
    with threadpool_limits(limits=1):
        mh = tao_mo_hinh_theo_ten("gp_da_nhiem", seed=0).fit(that_hoc, that_hoc)
        dd = mh.predict(kiem_tra)
    x = mh._ma_hoa_x(kiem_tra)
    with torch.no_grad():
        for cot, gp_muc in zip(["logCsp_sd", "logVbar_sd"], mh.gp_):
            ham_an = gp_muc(x)
            du_doan = gp_muc.likelihood(ham_an)
            sd_dd = dd[cot].to_numpy()
            np.testing.assert_allclose(sd_dd, du_doan.stddev.numpy(), rtol=1e-12, atol=0)
            assert (sd_dd > ham_an.stddev.numpy()).all()


def test_gp_da_nhiem_du_doan_khong_phu_thuoc_co_lo(bang):
    import pandas as pd

    lan = chia_kb1(bang)[0]
    that_hoc = bang.loc[lan.hoc]
    with threadpool_limits(limits=1):
        mh = tao_mo_hinh_theo_ten("gp_da_nhiem", seed=0).fit(that_hoc, that_hoc)
        nho = mh.predict(bang)
        lo_lon = pd.concat([bang] * 20, ignore_index=True)  # 960 điểm: vượt ngưỡng 800 chuyển sang CG của gpytorch
        lon = mh.predict(lo_lon).iloc[:len(bang)]
    np.testing.assert_allclose(lon.to_numpy(), nho.to_numpy(), rtol=1e-6)


def test_tabpfn_sd_tu_quantile(bang, tmp_path, monkeypatch):
    from tabpfn import TabPFNRegressor
    from tabpfn.architectures.tabpfn_v2 import TabPFNV2Config

    tep = tmp_path / "tabpfn-v2-regressor.ckpt"
    tep.write_bytes(b"v2-gia")
    monkeypatch.setenv("GCD_TABPFN_CKPT", str(tep))

    class _TabPFNGia:
        def __init__(self, dau_ra):
            self.dau_ra = dau_ra
            self.configs_ = [MagicMock(spec=TabPFNV2Config)]

        def fit(self, x, y):
            return self

        def predict(self, x, output_type=None, quantiles=None):
            assert output_type == "quantiles"
            assert quantiles == [0.025, 0.5, 0.975]
            n = len(x)
            q025 = np.full(n, self.dau_ra[0])
            q50 = np.full(n, self.dau_ra[1])
            q975 = np.full(n, self.dau_ra[2])
            return np.vstack([q025, q50, q975])

    cac_quantile = [(1.0, 2.0, 3.0), (-0.5, 0.25, 1.5)]
    it = iter(cac_quantile)
    monkeypatch.setattr(
        TabPFNRegressor,
        "create_default_for_version",
        staticmethod(lambda *args, **kwargs: _TabPFNGia(next(it))),
    )

    lan = chia_kb1(bang)[0]
    that_hoc, kiem_tra = bang.loc[lan.hoc], bang.loc[lan.kiem_tra]
    mh = tao_mo_hinh_theo_ten("tabpfn", seed=0).fit(that_hoc, that_hoc)
    dd = mh.predict(kiem_tra)

    np.testing.assert_allclose(dd["Csp_hat"], np.exp(2.0), rtol=1e-12, atol=0)
    np.testing.assert_allclose(dd["Vbar_hat"], np.exp(0.25), rtol=1e-12, atol=0)
    np.testing.assert_allclose(dd["logCsp_sd"], (3.0 - 1.0) / (2 * 1.959964), rtol=1e-12, atol=0)
    np.testing.assert_allclose(dd["logVbar_sd"], (1.5 - (-0.5)) / (2 * 1.959964), rtol=1e-12, atol=0)


def test_tabpfn_tu_tai_checkpoint_nguyen_tu_va_kiem_kich_thuoc(tmp_path, monkeypatch):
    class _PhanHoiGia(io.BytesIO):
        def __init__(self, du_lieu: bytes, content_length: int):
            super().__init__(du_lieu)
            self.headers = {"Content-Length": str(content_length)}

    dich = tmp_path / "cache" / "tabpfn-v2-regressor.ckpt"
    monkeypatch.setenv("GCD_TABPFN_CKPT", str(dich))

    monkeypatch.setattr("ml.mo_hinh_moi.urlopen", lambda url, timeout=120: _PhanHoiGia(b"thieu", 100))
    with pytest.raises(RuntimeError, match="Tệp tải về không đủ dung lượng"):
        chuan_bi_tabpfn()
    assert not dich.exists()
    assert list(dich.parent.iterdir()) == []

    noi_dung = b"noi dung checkpoint gia v2"
    monkeypatch.setattr(
        "ml.mo_hinh_moi.urlopen",
        lambda url, timeout=120: _PhanHoiGia(noi_dung, len(noi_dung)),
    )
    assert chuan_bi_tabpfn() == dich
    assert dich.read_bytes() == noi_dung
    assert list(dich.parent.iterdir()) == [dich]

    def _khong_tai(*args, **kwargs):
        raise AssertionError("Không được tải lại khi tệp checkpoint đã tồn tại")

    monkeypatch.setattr("ml.mo_hinh_moi.urlopen", _khong_tai)
    assert chuan_bi_tabpfn() == dich
