# -*- mode: python ; coding: utf-8 -*-
import json
import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

GOC = Path(SPECPATH).resolve().parent
TEN = "GCD-Predict"
# build_exe.ps1 truyền thư mục best qua GCD_BEST_BUILD; chỉ đóng gói torch khi best cần.
BEST = Path(os.environ.get("GCD_BEST_BUILD", GOC / "ket_qua" / "giai_doan_2" / "best"))
GOI_NANG = {"gp_da_nhiem": ("torch", "gpytorch", "linear_operator"),
            "tabpfn": ("torch", "tabpfn"),
            "tabm": ("torch", "tabm", "rtdl_num_embeddings")}
TAT_CA_GOI_NANG = ("torch", "torchvision", "gpytorch", "linear_operator", "tabpfn", "tabm", "rtdl_num_embeddings")
mo_hinh_best = {json.loads(p.read_text(encoding="utf-8"))["cau_hinh"]["mo_hinh"] for p in BEST.glob("best_*.json")}
goi_can = sorted({g for ten in mo_hinh_best for g in GOI_NANG.get(ten, ())})
print(f"Best trong {BEST}: {sorted(mo_hinh_best)}; gói nặng đóng gói: {goi_can or 'không'}")

# PyInstaller 6 đặt cả ml/du_lieu.py (đường dẫn __file__) và data/ dưới _internal.
datas = [(str(GOC / "data" / "so_lieu_goc_dang_dai.csv"), "data")]
for goi in ("numpy", "scikit-learn"):
    datas += copy_metadata(goi)  # ml.luu_best.tai_best kiểm tra phiên bản đã lưu.


def khong_phai_test(ten):
    return "tests" not in ten.split(".")


hiddenimports = [*collect_submodules("ml"), *collect_submodules("sklearn", filter=khong_phai_test),
                 "scipy._lib.array_api_compat.numpy", "scipy.linalg.cython_blas", "scipy.linalg.cython_lapack",
                 "joblib.numpy_pickle", "openpyxl"]
for goi in goi_can:
    if goi != "torch":  # torch đã có hook riêng của PyInstaller.
        hiddenimports += collect_submodules(goi, filter=khong_phai_test)
        datas += collect_data_files(goi)
    datas += copy_metadata(goi)
# QtSvg phải giữ: matplotlib.backends.qt_compat import PySide6.QtSvg khi nạp QtAgg.
qt_khong_dung = (
    "QtBluetooth", "QtDBus", "QtDesigner", "QtHelp", "QtMultimedia", "QtMultimediaWidgets", "QtNetwork",
    "QtOpenGL", "QtOpenGLWidgets", "QtPdf", "QtPdfWidgets", "QtPrintSupport", "QtQml", "QtQuick",
    "QtQuickWidgets", "QtSql", "QtSvgWidgets", "QtTest", "QtWebChannel", "QtWebEngineCore",
    "QtWebEngineWidgets",
)

analysis = Analysis(
    [str(GOC / "app" / "__main__.py")],
    pathex=[str(GOC)],
    datas=datas,
    hiddenimports=hiddenimports,
    # GUI dùng FigureCanvasQTAgg; các mô-đun CLI ml dùng Agg.
    hooksconfig={"matplotlib": {"backends": ["QtAgg", "Agg"]}},
    excludes=["PyQt5", "PyQt6", "PySide2", "tkinter", "IPython", "pytest",
              *[f"PySide6.{m}" for m in qt_khong_dung],
              *[g for g in TAT_CA_GOI_NANG if g not in goi_can]],
)
pyz = PYZ(analysis.pure)
exe = EXE(pyz, analysis.scripts, exclude_binaries=True, name=TEN, console=False,
          contents_directory="_internal", upx=False)
coll = COLLECT(exe, analysis.binaries, analysis.datas, name=TEN, upx=False)
