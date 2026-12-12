"""Rút gọn kết quả Giai đoạn 1 còn 4 mô hình tốt nhất (không huấn luyện lại).

Lọc `ket_qua_kb1_kb4.csv` của một thư mục kết quả đầy đủ (mặc định `ket_qua/giai_doan_1_moi`)
sang thư mục mới, chỉ giữ 4 mô hình có điểm tổng hợp KB1+KB2 tốt nhất và các đường đối chứng.
Ghi `rut_gon.json` để `ml.dong_goi` / `ml.giai_doan_2` chỉ kiểm độ đầy đủ của các mô hình này.

    python -X utf8 -m ml.rut_gon --nguon ket_qua/giai_doan_1_moi --dich ket_qua/giai_doan_1_gon

Sau đó chạy so_sanh / ve_hinh_ch5 / luu_best / dong_goi trên thư mục đích (xem TIEN_DO_RUT_GON.md).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

import pandas as pd

# Điểm tổng hợp (trung bình MAPE Csp, Pd của KB1 và KB2), cấu hình tốt nhất mỗi mô hình,
# theo giai_doan_1_moi/best/xep_hang_chung.csv: SVR 24,61; GP đa nhiệm 28,29; MLP 28,50; GPR 28,66.
MO_HINH_GON = ("svr", "gp_da_nhiem", "mlp", "gpr")
# Đường đối chứng: không phải mô hình học máy, chỉ giữ làm mốc so sánh trong báo cáo.
DOI_CHUNG = ("chon_dang_ham", "tb_theo_muc")
TEP_DANH_DAU = "rut_gon.json"


def doc_danh_sach(thu_muc) -> list[str] | None:
    """Danh sách mô hình được giữ nếu thư mục là bản rút gọn, ngược lại None."""
    p = Path(thu_muc) / TEP_DANH_DAU
    if not p.is_file():
        return None
    return list(json.loads(p.read_text(encoding="utf-8"))["giu"])


def rut_gon(nguon, dich, mo_hinh=MO_HINH_GON, doi_chung=DOI_CHUNG):
    nguon, dich = Path(nguon), Path(dich)
    csv = nguon / "ket_qua_kb1_kb4.csv"
    if not csv.is_file():
        raise ValueError(f"Không có {csv}.")
    if dich.exists() and any(dich.iterdir()):
        raise ValueError(f"Thư mục đích {dich} đã có dữ liệu; chọn thư mục mới hoặc xóa thủ công.")
    dich.mkdir(parents=True, exist_ok=True)
    giu = [*mo_hinh, *doi_chung]
    thong_ke = {}
    for ten in ("ket_qua_kb1_kb4.csv", "thoi_gian_don_vi.csv"):
        if not (nguon / ten).is_file():
            continue
        # Đọc dạng chuỗi để giữ nguyên từng giá trị (khóa resume/kiểm kê không bị đổi kiểu).
        b = pd.read_csv(nguon / ten, dtype=str, keep_default_na=False, na_filter=False)
        loc = b.loc[b.mo_hinh.isin(giu)]
        loc.to_csv(dich / ten, index=False, encoding="utf-8")
        thong_ke[ten] = dict(truoc=len(b), sau=len(loc))
    for ten in ("moi_truong.json", "chay_moi_gp.log"):
        if (nguon / ten).is_file():
            shutil.copy2(nguon / ten, dich / ten)
    if (nguon / "gcdsim").is_dir():
        shutil.copytree(nguon / "gcdsim", dich / "gcdsim")
    (dich / TEP_DANH_DAU).write_text(json.dumps(dict(
        nguon=str(nguon), mo_hinh=list(mo_hinh), doi_chung=list(doi_chung), giu=giu,
        ly_do="4 mô hình có điểm tổng hợp KB1+KB2 tốt nhất (giai_doan_1_moi/best/xep_hang_chung.csv); "
              "đối chứng chỉ làm mốc so sánh.",
        thong_ke=thong_ke, thoi_diem=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    ), ensure_ascii=False, indent=2), encoding="utf-8")
    return thong_ke


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--nguon", default="ket_qua/giai_doan_1_moi")
    p.add_argument("--dich", default="ket_qua/giai_doan_1_gon")
    a = p.parse_args(argv)
    tk = rut_gon(a.nguon, a.dich)
    for ten, v in tk.items():
        print(f"{ten}: {v['truoc']:,} → {v['sau']:,} hàng")
    print(f"Đã tạo {a.dich}; giữ: {', '.join((*MO_HINH_GON, *DOI_CHUNG))}.")


if __name__ == "__main__":
    main()
