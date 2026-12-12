# Hướng dẫn train lại mô hình (Giai đoạn 1) và cập nhật sản phẩm

Mọi lệnh chạy trong **PowerShell**, đứng ở thư mục `Code/`:

```powershell
cd D:\Project\ScientificProject\Code
```

## 0. Chọn đúng việc cần làm

| Tình huống | Làm mục | Thời gian máy (16 luồng) |
|---|---|---|
| Đã có kết quả Giai đoạn 1, chỉ thêm 4 mô hình mới (`gpr_lai`, `gp_da_nhiem`, `tabpfn`, `tabm`) | 2 → 3 → 4 → 5 | xem bảng mục 2 |
| Lab sửa/bổ sung số đo trong `data/` | 6 (train lại toàn bộ) → 3 → 4 → 5 | ~10–20 giờ |
| Chỉ muốn chọn lại best / sinh lại bảng, hình, ZIP | 3 → 4 → 5 | vài phút |

Quy tắc chung:
- **Chạy lại đúng lệnh cũ = chạy tiếp**: bộ chạy bỏ qua đơn vị đã đủ 10 seed. Ngắt bằng **Ctrl+C** an toàn.
- **Không chạy hai lệnh `ml.chay_kb1_kb4` cùng lúc vào cùng một thư mục kết quả** (cùng ghi một CSV).
- Tắt chế độ ngủ của máy khi chạy lâu. Muốn vẫn dùng máy, giảm `--n-jobs` (ví dụ `8`).
- Xem tiến độ bất cứ lúc nào khi không có lệnh đang ghi:
  `.venv\Scripts\python.exe -X utf8 -m ml.dong_goi --thu-muc <thư mục> --chi-tien-do`

## 1. Chuẩn bị môi trường (một lần)

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
# Gói cho 4 mô hình mới: cài torch bản CPU TRƯỚC (tránh bản CUDA ~2,5 GB)
.venv\Scripts\python.exe -m pip install "torch>=2.5" --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -r requirements-moi.txt
# Tải checkpoint TabPFN v2 (44 MB, công khai, không cần tài khoản)
.venv\Scripts\python.exe -X utf8 -c "from ml.mo_hinh_moi import chuan_bi_tabpfn; print(chuan_bi_tabpfn())"
# Kiểm tra mã
.venv\Scripts\python.exe -X utf8 -m pytest -q tests
```

- Checkpoint nằm ở `%LOCALAPPDATA%\gcd_tabpfn\tabpfn-v2-regressor.ckpt`; muốn để chỗ khác thì đặt biến môi trường `GCD_TABPFN_CKPT`. Mã **chỉ dùng TabPFN v2**; nếu thấy cửa sổ đòi đăng nhập Prior Labs là cài sai checkpoint.
- Giữ nguyên phiên bản NumPy/scikit-learn đã dùng (2.5.3 / 1.9.1, ghi trong `moi_truong.json`): `best_*.joblib` lưu theo phiên bản này.

## 2. Thêm 4 mô hình mới vào kết quả Giai đoạn 1 có sẵn

Làm trên **bản sao** để giữ nguyên kết quả gốc:

```powershell
Copy-Item -Recurse ket_qua\giai_doan_1 ket_qua\giai_doan_1_moi
Remove-Item ket_qua\giai_doan_1_moi\manifest.json
$R = "ket_qua/giai_doan_1_moi"
```

Chạy lần lượt (mỗi lệnh xong mới chạy lệnh sau). Tách theo mô hình để mô hình nhanh có kết quả sớm:

```powershell
.venv\Scripts\python.exe -X utf8 -m ml.chay_kb1_kb4 --nhom moi --thu-muc $R --n-jobs 8  --mo-hinh gpr_lai gp_da_nhiem
.venv\Scripts\python.exe -X utf8 -m ml.chay_kb1_kb4 --nhom moi --thu-muc $R --n-jobs 14 --mo-hinh tabpfn
.venv\Scripts\python.exe -X utf8 -m ml.chay_kb1_kb4 --nhom moi --thu-muc $R --n-jobs 8  --mo-hinh tabm   # 16 luồng nhanh hơn nhưng máy lag
```

Nhóm `moi` = 47 lần chia (KB1 32, KB2 8, KB2 bỏ 0,075 7) × 7 cấu hình × 10 seed = **329 đơn vị**:

| Mô hình | Cấu hình | Đơn vị | Thời gian đo trên máy này |
|---|---|---:|---|
| `gpr_lai` (đường cong vật lý + GPR phần dư) | A; C×100 σ3% | 94 | 21 phút cho cả `gpr_lai` + `gp_da_nhiem` (8 luồng) |
| `gp_da_nhiem` (GP đa nhiệm, gpytorch) | A | 47 | (cùng dòng trên) |
| `tabpfn` (TabPFN v2) | A; C×10 σ3% | 94 | 54 phút (14 luồng) |
| `tabm` (TabM, k = 32, batch 32, 3000 bước) | C×100; C×1000 σ3% | 94 | phần lớn thời gian của nhóm; xem dòng `ETA` khi chạy |

A = chỉ số đo thật; C×n = GCD-Sim neo số đo, n mẫu ảo mỗi điểm, sinh lại **chỉ từ phần học** của từng lần chia.

## 3. Chọn best, sinh bảng/hình, đóng gói ZIP

```powershell
.venv\Scripts\python.exe -X utf8 -m ml.so_sanh --thu-muc $R
.venv\Scripts\python.exe -X utf8 -m ml.ve_hinh_ch5 --thu-muc $R --ung-dung
.venv\Scripts\python.exe -X utf8 -m ml.luu_best --thu-muc $R
.venv\Scripts\python.exe -X utf8 -m ml.dong_goi --thu-muc $R --out ket_qua/san_pham_giai_doan_1_moi.zip
```

Đọc kết quả:
- `$R\best\xep_hang_chung.csv`: bảng xếp hạng; điểm = trung bình (MAPE Csp + MAPE Pd)/2 của KB1 và KB2 trên **điểm thật bị giấu**, càng thấp càng tốt.
- `$R\best\best_chung.json` (khuyên dùng), `best_co_khoang.json` (có khoảng 95%: chọn trong `gpr`, `gpr_lai`, `gp_da_nhiem`, `tabpfn`), `best_KB1.json`, `best_KB2.json`.
- `luu_best` tự chọn theo số liệu; mô hình mới chỉ thay best khi điểm thấp hơn. Không sửa tay best.
- `dong_goi` dừng và liệt kê việc còn thiếu nếu nhóm nào chưa đủ seed (nhóm `moi` là nhóm bắt buộc).

## 4. Giai đoạn 2: nhận sản phẩm, ứng dụng, chép vào báo cáo

Nhận vào thư mục **mới** để không đè bản cũ:

```powershell
.venv\Scripts\python.exe -X utf8 -m ml.giai_doan_2 tat_ca ket_qua/san_pham_giai_doan_1_moi.zip --thu-muc ket_qua/giai_doan_2_moi --bao-cao ../Report/Report
.venv\Scripts\python.exe -X utf8 -m ml.vung_ung_dung --best ket_qua/giai_doan_2_moi/best/best_chung.joblib --thu-muc ket_qua/giai_doan_2_moi
.venv\Scripts\python.exe -X utf8 -m ml.giai_doan_2 bao_cao --thu-muc ket_qua/giai_doan_2_moi --bao-cao ../Report/Report
```

`bao_cao` thay thư mục `../Report/Report/ket_qua_ch5/` (chỉ thư mục do công cụ tạo). Sau đó mở báo cáo, cập nhật lời văn Chương 5 theo bảng mới.

## 5. Cập nhật app GCD-Predict

```powershell
powershell -ExecutionPolicy Bypass -File app\build_exe.ps1 -Best ket_qua\giai_doan_2_moi\best
dist\GCD-Predict\GCD-Predict.exe --tu-kiem
Get-Content dist\GCD-Predict\tu_kiem.txt
```

- Bản build tự đọc `best_*.json`: chỉ đóng gói torch/gpytorch/TabPFN/TabM khi một best dùng chúng (app lớn thêm vài trăm MB); best là TabPFN thì checkpoint được chép vào `mo_hinh\` để chạy không cần mạng.
- `tu_kiem.txt` phải ghi **OK** cho cả 4 mô hình, rồi mới gửi `dist\GCD-Predict_win64.zip`.
- Cập nhật nhanh máy đã cài app: chép cặp `best_*.joblib/json` mới vào `mo_hinh\` — chỉ dùng được khi best mới **không** cần torch; nếu cần torch phải gửi bản build mới.

## 6. Train lại toàn bộ (khi số liệu `data/` thay đổi)

Thư mục mới, chạy đủ GCD-Sim và 7 nhóm (theo ba phiên như README):

```powershell
$R = "ket_qua/giai_doan_1_lan2"
.venv\Scripts\python.exe -X utf8 -m ml.chay_kb1_kb4 --kiem-tra-ghi --thu-muc $R
.venv\Scripts\python.exe -X utf8 -m gcdsim.gcdsim data/so_lieu_GCD.xlsx --out $R/gcdsim/du_lieu_ao_480000.xlsx --seed 42
.venv\Scripts\python.exe -X utf8 -m gcdsim.ve_hinh data/so_lieu_GCD.xlsx $R/gcdsim/hinh
.venv\Scripts\python.exe -X utf8 -m gcdsim.do_nhay data/so_lieu_GCD.xlsx $R/gcdsim/do_nhay.csv
foreach ($nhom in "chinh","du_lieu_ao","so_mau","sigma","kb3","kb4") {
    .venv\Scripts\python.exe -X utf8 -m ml.chay_kb1_kb4 --nhom $nhom --thu-muc $R --n-jobs -1
}
.venv\Scripts\python.exe -X utf8 -m ml.chay_kb1_kb4 --nhom moi --thu-muc $R --n-jobs 8  --mo-hinh gpr_lai gp_da_nhiem
.venv\Scripts\python.exe -X utf8 -m ml.chay_kb1_kb4 --nhom moi --thu-muc $R --n-jobs 14 --mo-hinh tabpfn
.venv\Scripts\python.exe -X utf8 -m ml.chay_kb1_kb4 --nhom moi --thu-muc $R --n-jobs 8  --mo-hinh tabm
```

Rồi làm mục 3 (thay `$R` và tên ZIP), mục 4, mục 5. Sửa `data/so_lieu_goc_dang_dai.csv` **và** `data/so_lieu_GCD.xlsx` cùng lúc để ML và GCD-Sim dùng chung số liệu; ghi lý do sửa từng điểm (điểm bất thường chỉ bỏ khi lab xác nhận lỗi).

Trên **Colab**: mở `notebooks/giai_doan_1_colab.ipynb`, mỗi phiên chạy Thiết lập 1–4; nhóm `moi` nằm ở Phiên 3 sau `kb4`: chạy ô chuẩn bị (cài torch CPU nếu thiếu, `requirements-moi.txt`, checkpoint TabPFN lưu trên Drive) **mỗi phiên mới**, rồi ô «Nhóm moi». Colab 2 vCPU chậm hơn máy này nhiều; TabM nên chạy local.

## 7. Lỗi thường gặp

| Hiện tượng | Xử lý |
|---|---|
| `Không dùng được checkpoint TabPFN v2…` | Chạy lại lệnh tải ở mục 1; kiểm `GCD_TABPFN_CKPT` trỏ đúng tệp `tabpfn-v2-regressor.ckpt` |
| Cửa sổ trình duyệt đòi đăng nhập Prior Labs | Đang dùng TabPFN bản khác v2 — dừng lại, cài đúng checkpoint mục 1 |
| `ModuleNotFoundError: torch/gpytorch/tabpfn/tabm` | Chưa cài `requirements-moi.txt` vào đúng `.venv` |
| Báo đơn vị dở dang khi chạy tiếp | Chạy lại đúng lệnh; chỉ thêm `--bo-don-vi-do-dang` khi thông báo yêu cầu và đã sao lưu CSV |
| `dong_goi` báo tệp best/bảng/hình cũ hơn CSV | Chạy lại toàn bộ mục 3 theo thứ tự |
| `pip` muốn đổi NumPy/scikit-learn | Dừng; cài lại đúng phiên bản trong `moi_truong.json` (`pip install numpy==2.5.3 scikit-learn==1.9.1`) |
| Máy quá nóng/chậm | Giảm `--n-jobs`; dừng Ctrl+C rồi chạy lại cùng lệnh để tiếp tục |
