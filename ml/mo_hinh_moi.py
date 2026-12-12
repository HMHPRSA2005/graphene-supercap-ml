"""Mô hình lai vật lý, GP đa nhiệm và hai mô hình cho dữ liệu bảng."""
from __future__ import annotations

from math import ceil
import os
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning, NotFittedError
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel

from .giao_dien import MoHinhCoSo, khung_du_doan
from .ma_hoa import BoMaHoa, DANH_MUC_TI_LE, giai_ma_y, ma_hoa_y
from .mo_hinh_nen import MoHinhDangHam

LUOI_MOI = {
    "gpr_lai": [{}],
    "gp_da_nhiem": [{}],
    "tabpfn": [{}],
    "tabm": [dict(d_block=256, n_blocks=2, lr=1e-3, weight_decay=1e-4, batch=32)],
}
TOI_DA_HANG_MOI = {"gpr_lai": 300, "gp_da_nhiem": 600, "tabpfn": 3000}


class _MoHinhMoi(MoHinhCoSo):
    def __init__(self, tham_so=None, kieu_ma_hoa="onehot", lam=1.0, seed=0):
        self.tham_so = {**LUOI_MOI[self.ten][0], **(tham_so or {})}
        self.kieu_ma_hoa, self.lam, self.seed = kieu_ma_hoa, lam, seed

    def _ma_hoa(self, bang_that_hoc):
        self.bo_ma_hoa_ = BoMaHoa(self.kieu_ma_hoa, self.lam).fit(bang_that_hoc)

    def _kiem_tra_da_fit(self):
        if not hasattr(self, "so_hang_hoc_"):
            raise NotFittedError("Cần gọi fit trước predict")


class MoHinhGPRLai(_MoHinhMoi):
    ten = "gpr_lai"
    ho_tro_khoang = True

    def _du_doan_nen(self, X):
        nen = self.nen_.predict(X)[["Csp_hat", "Vbar_hat"]].to_numpy(float)
        hop_le = (np.isfinite(nen) & (nen > 0)).all(axis=1)
        return nen, hop_le

    def fit(self, bang_hoc, bang_that_hoc):
        self._ma_hoa(bang_that_hoc)
        self.nen_ = MoHinhDangHam("auto").fit(bang_that_hoc, bang_that_hoc)
        nen, hop_le = self._du_doan_nen(bang_hoc)
        if not hop_le.any():
            raise ValueError("GPR lai không có điểm học nào có dự đoán nền hợp lệ.")
        x = self.bo_ma_hoa_.transform(bang_hoc)[hop_le]
        du = ma_hoa_y(bang_hoc.loc[hop_le]) - np.log(nen[hop_le])
        kernel = (ConstantKernel(1.0, (1e-3, 1e3))
                  * RBF(np.ones(x.shape[1]), (1e-2, 1e3))
                  + WhiteKernel(0.01, (1e-6, 1.0)))
        self.gp_ = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            for y in du.T:
                gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=self.seed)
                self.gp_.append(gp.fit(x, y))
        self.so_hang_hoc_ = len(x)
        return self

    def predict(self, X):
        self._kiem_tra_da_fit()
        nen, hop_le = self._du_doan_nen(X)
        y = np.full_like(nen, np.nan)
        sd = np.full_like(nen, np.nan)
        if hop_le.any():
            x = self.bo_ma_hoa_.transform(X.loc[hop_le])
            for i, gp in enumerate(self.gp_):
                du, sd[hop_le, i] = gp.predict(x, return_std=True)
                y[hop_le, i] = nen[hop_le, i] * np.exp(du)
        return khung_du_doan(X, y[:, 0], y[:, 1], sd[:, 0], sd[:, 1])


def _tao_icm(x, y):
    import gpytorch as gp
    import torch

    class GPChinhXac(gp.models.ExactGP):
        def __init__(self, x, y):
            super().__init__(x, y, gp.likelihoods.GaussianLikelihood())
            self.mean = gp.means.ConstantMean()
            self.mean.initialize(constant=y.mean())
            self.doc = gp.means.LinearMean(1, bias=False)
            self.bu = torch.nn.Parameter(torch.zeros(len(DANH_MUC_TI_LE)))
            self.k_j = (gp.kernels.RBFKernel(active_dims=(0,))
                        + gp.kernels.LinearKernel(active_dims=(0,)))
            self.k_dien_cuc = gp.kernels.IndexKernel(
                num_tasks=len(DANH_MUC_TI_LE), rank=2, active_dims=(1,))

        def forward(self, x):
            mu = self.mean(x) + self.doc(x[..., :1]) + self.bu[x[..., 1].long()]
            return gp.distributions.MultivariateNormal(mu, self.k_j(x).mul(self.k_dien_cuc(x)))

    return GPChinhXac(x, y).double()


_LO_GP = 200


class MoHinhGPDaNhiem(_MoHinhMoi):
    ten = "gp_da_nhiem"
    ho_tro_khoang = True

    def __init__(self, tham_so=None, kieu_ma_hoa="onehot", lam=1.0, seed=0):
        if kieu_ma_hoa != "onehot":
            raise ValueError("GP đa nhiệm chỉ hỗ trợ onehot; không áp dụng KB4")
        super().__init__(tham_so, kieu_ma_hoa, lam, seed)

    def _ma_hoa_x(self, bang):
        import torch

        j = self.bo_ma_hoa_.j_chuan_hoa(bang["J"])
        try:
            chi_so = [self.bo_ma_hoa_._vi_tri[round(r, 9)] for r in bang["ratio"]]
        except KeyError as exc:
            raise ValueError(f"Tỉ lệ {exc.args[0]} không thuộc danh mục điện cực") from exc
        return torch.from_numpy(np.column_stack((j, chi_so)))

    def fit(self, bang_hoc, bang_that_hoc):
        import gpytorch as gp
        import torch

        torch.set_num_threads(1)
        torch.manual_seed(self.seed)
        self._ma_hoa(bang_that_hoc)
        self.x_hoc_ = self._ma_hoa_x(bang_hoc)
        self.y_hoc_ = torch.from_numpy(ma_hoa_y(bang_hoc).T.copy())
        self.gp_ = []
        for y in self.y_hoc_:
            mh = _tao_icm(self.x_hoc_, y)
            toi_uu = torch.optim.Adam(mh.parameters(), lr=0.05)
            mll = gp.mlls.ExactMarginalLogLikelihood(mh.likelihood, mh)
            for _ in range(300):
                toi_uu.zero_grad()
                loss = -mll(mh(self.x_hoc_), y)
                loss.backward()
                toi_uu.step()
            self.gp_.append(mh.eval())
        self.so_hang_hoc_ = len(bang_hoc)
        return self

    def predict(self, X):
        import gpytorch as gp
        import torch

        self._kiem_tra_da_fit()
        torch.set_num_threads(1)
        x = self._ma_hoa_x(X)
        # Mặc định gpytorch giải bằng CG khi ma trận > 800 (48 điểm học + điểm dự đoán); với GP này CG
        # sai rất lớn trên lưới dày (Csp 1181 thay vì 857 F/g), nên ép dùng Cholesky ở mọi cỡ lô. Cholesky
        # trên lô lớn rất chậm (2001 điểm ≈ 70 s), vì vậy chia lô 200 điểm; điểm dự đoán độc lập nhau nên
        # chia lô không đổi kết quả.
        csp, vb, sd_csp, sd_vb = ([] for _ in range(4))
        with torch.no_grad(), gp.settings.max_cholesky_size(10**6):
            for i in range(0, len(x), _LO_GP):
                dd = [mh.likelihood(mh(x[i:i + _LO_GP])) for mh in self.gp_]
                csp.append(dd[0].mean.exp().numpy())
                vb.append(dd[1].mean.exp().numpy())
                sd_csp.append(dd[0].stddev.numpy())
                sd_vb.append(dd[1].stddev.numpy())
        return khung_du_doan(X, *(np.concatenate(v) for v in (csp, vb, sd_csp, sd_vb)))

    def __getstate__(self):
        state = vars(self).copy()
        if "gp_" in state:
            state["trong_so_gp"] = [mh.state_dict() for mh in state.pop("gp_")]
        return state

    def __setstate__(self, state):
        trong_so = state.pop("trong_so_gp", None)
        vars(self).update(state)
        if trong_so is not None:
            import torch

            with torch.random.fork_rng(devices=[]):
                self.gp_ = []
                for y, p in zip(self.y_hoc_, trong_so):
                    mh = _tao_icm(self.x_hoc_, y)
                    mh.load_state_dict(p)
                    self.gp_.append(mh.eval())


_TEN_CKPT = "tabpfn-v2-regressor.ckpt"
_URL_CKPT = "https://huggingface.co/Prior-Labs/TabPFN-v2-reg/resolve/main/" + _TEN_CKPT


def duong_dan_tabpfn() -> Path:
    """Đường dẫn dự kiến, kể cả khi chưa tải checkpoint."""
    mac_dinh = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".cache") / "gcd_tabpfn" / _TEN_CKPT
    return Path(os.environ.get("GCD_TABPFN_CKPT") or mac_dinh).expanduser().absolute()


def _tai_checkpoint(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tam = None
    try:
        # Chỉ công bố file sau khi tải xong; các worker không đọc dữ liệu ghi dở.
        with urlopen(_URL_CKPT, timeout=120) as nguon, NamedTemporaryFile(
            dir=path.parent, delete=False
        ) as dich:
            tam = Path(dich.name)
            copyfileobj(nguon, dich)
            kich_thuoc = nguon.headers.get("Content-Length")
            if kich_thuoc and dich.tell() != int(kich_thuoc):
                raise OSError("Tệp tải về không đủ dung lượng.")
        tam.replace(path)
    finally:
        if tam is not None:
            tam.unlink(missing_ok=True)


def chuan_bi_tabpfn() -> Path:
    """Tải checkpoint công khai nếu cần; không giao việc tải cho TabPFN."""
    from tabpfn.constants import ModelVersion
    from tabpfn.model_loading import resolve_model_version

    path = duong_dan_tabpfn()
    try:
        # TabPFN còn suy phiên bản từ TÊN tệp (không chỉ từ factory).
        if resolve_model_version(path) != ModelVersion.V2:
            raise ValueError("Tên tệp chỉ đến phiên bản khác v2.")
        if not path.exists():
            _tai_checkpoint(path)
        if not path.is_file() or not path.stat().st_size:
            raise ValueError("Đường dẫn không phải tệp checkpoint có dữ liệu.")
    except Exception as exc:
        raise _loi_checkpoint(path, exc) from exc
    return path


def _loi_checkpoint(path, exc):
    return RuntimeError(f"Không dùng được checkpoint TabPFN v2 tại «{path}»: {exc}. "
                        "Hãy kiểm tra tệp hoặc đặt GCD_TABPFN_CKPT trỏ tới checkpoint v2.")


class MoHinhTabPFN(_MoHinhMoi):
    ten = "tabpfn"
    ho_tro_khoang = True

    def _khop(self):
        import torch
        from tabpfn import TabPFNRegressor
        from tabpfn.architectures.tabpfn_v2 import TabPFNV2Config
        from tabpfn.constants import ModelVersion
        from tabpfn.preprocessing import PreprocessorConfig

        torch.set_num_threads(1)
        path = chuan_bi_tabpfn()
        # Tiền xử lý mặc định của TabPFN v2, trừ SVD toàn cục: one-hot cân bằng tạo giá trị
        # suy biến nên cơ sở SVD đổi theo nhiễu số học, làm dự đoán không tái lập.
        tien_xu_ly = [PreprocessorConfig("quantile_uni", append_original=True,
                                         categorical_name="ordinal_very_common_categories_shuffled",
                                         global_transformer_name=None),
                      PreprocessorConfig("safepower", categorical_name="onehot")]
        try:
            self.bo_hoi_quy_ = []
            for y in self.y_hoc_.T:
                mh = TabPFNRegressor.create_default_for_version(
                    ModelVersion.V2, model_path=path, device="cpu", random_state=self.seed,
                    n_estimators=8, ignore_pretraining_limits=len(self.x_hoc_) > 1000,
                    inference_config={"PREPROCESS_TRANSFORMS": tien_xu_ly},
                )
                mh.fit(self.x_hoc_, y)
                if not all(isinstance(c, TabPFNV2Config) for c in mh.configs_):
                    raise ValueError("Kiến trúc trong tệp không phải TabPFN v2.")
                self.bo_hoi_quy_.append(mh)
        except Exception as exc:
            raise _loi_checkpoint(path, exc) from exc

    def fit(self, bang_hoc, bang_that_hoc):
        self._ma_hoa(bang_that_hoc)
        self.x_hoc_ = self.bo_ma_hoa_.transform(bang_hoc)
        self.y_hoc_ = ma_hoa_y(bang_hoc)
        self._khop()
        self.so_hang_hoc_ = len(bang_hoc)
        return self

    def predict(self, X):
        import torch

        self._kiem_tra_da_fit()
        torch.set_num_threads(1)
        x = self.bo_ma_hoa_.transform(X)
        q = np.asarray([mh.predict(x, output_type="quantiles", quantiles=[0.025, 0.5, 0.975])
                        for mh in self.bo_hoi_quy_])
        csp, vb = np.exp(q[:, 1])
        sd_csp, sd_vb = (q[:, 2] - q[:, 0]) / (2 * 1.959964)
        return khung_du_doan(X, csp, vb, sd_csp, sd_vb)

    def __getstate__(self):
        state = vars(self).copy()
        state.pop("bo_hoi_quy_", None)
        return state

    def __setstate__(self, state):
        vars(self).update(state)
        if hasattr(self, "so_hang_hoc_"):
            self._khop()


class MoHinhTabM(_MoHinhMoi):
    ten = "tabm"

    def _tao_mang(self):
        from tabm import TabM

        return TabM.make(n_num_features=self.bo_ma_hoa_.so_chieu, d_out=2, k=32,
                         d_block=self.tham_so["d_block"], n_blocks=self.tham_so["n_blocks"])

    def fit(self, bang_hoc, bang_that_hoc):
        import torch
        from torch.nn.functional import mse_loss

        so_buoc, batch = self.tham_so.get("so_buoc", 3000), self.tham_so["batch"]
        if any(not isinstance(v, (int, np.integer)) or v < 1 for v in (so_buoc, batch)):
            raise ValueError("so_buoc và batch phải là số nguyên dương")
        torch.set_num_threads(1)
        torch.manual_seed(self.seed)
        self._ma_hoa(bang_that_hoc)
        x = torch.as_tensor(self.bo_ma_hoa_.transform(bang_hoc), dtype=torch.float32)
        y = ma_hoa_y(bang_hoc)
        self.y_trung_binh_ = y.mean(axis=0)
        self.y_do_lech_ = y.std(axis=0)
        self.y_do_lech_[self.y_do_lech_ == 0] = 1.0
        y = torch.as_tensor((y - self.y_trung_binh_) / self.y_do_lech_, dtype=torch.float32)
        self.mang_ = self._tao_mang()
        toi_uu = torch.optim.AdamW(self.mang_.parameters(), lr=self.tham_so["lr"],
                                  weight_decay=self.tham_so["weight_decay"])
        co_lo = min(batch, len(x))
        so_vong = ceil(so_buoc / ceil(len(x) / co_lo))
        for _ in range(so_vong):
            for i in torch.randperm(len(x)).split(co_lo):
                toi_uu.zero_grad()
                y_hat = self.mang_(x[i])
                # Huấn luyện mỗi thành viên với cùng đích, lấy trung bình khi dự đoán.
                mse_loss(y_hat, y[i, None, :].expand_as(y_hat)).backward()
                toi_uu.step()
        self.mang_.eval()
        self.so_hang_hoc_ = len(x)
        return self

    def predict(self, X):
        import torch

        self._kiem_tra_da_fit()
        torch.set_num_threads(1)
        x = torch.as_tensor(self.bo_ma_hoa_.transform(X), dtype=torch.float32)
        with torch.inference_mode():
            y = torch.cat([self.mang_(lo).mean(dim=1) for lo in x.split(256)]).numpy()
        csp, vb = giai_ma_y(y * self.y_do_lech_ + self.y_trung_binh_)
        return khung_du_doan(X, csp, vb)

    def __getstate__(self):
        state = vars(self).copy()
        if "mang_" in state:
            state["trong_so_mang"] = state.pop("mang_").state_dict()
        return state

    def __setstate__(self, state):
        trong_so = state.pop("trong_so_mang", None)
        vars(self).update(state)
        if trong_so is not None:
            import torch

            with torch.random.fork_rng(devices=[]):
                self.mang_ = self._tao_mang()
            self.mang_.load_state_dict(trong_so)
            self.mang_.eval()


LOP_MO_HINH_MOI = {mh.ten: mh for mh in (MoHinhGPRLai, MoHinhGPDaNhiem, MoHinhTabPFN, MoHinhTabM)}
