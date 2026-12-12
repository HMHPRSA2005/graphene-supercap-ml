# Tự chạy tiếp TabM và hoàn tất sản phẩm (sau khi khởi động lại máy)

Trạng thái lúc dừng (26/11, ~06:50): nhóm `moi` đã xong `gpr_lai`, `gp_da_nhiem`, `tabpfn`. **TabM xong 64/94 đơn vị** (toàn bộ KB1); còn **30 đơn vị** (KB2 và KB2 bỏ điểm 0,075 @ 200 mA). Kết quả đã lưu trong `ket_qua\giai_doan_1_moi\ket_qua_kb1_kb4.csv`; chạy lại cùng lệnh sẽ **tự bỏ qua phần đã xong**.

Chi tiết từng lệnh, lỗi thường gặp, train lại từ đầu: [HUONG_DAN_TRAIN_LAI.md](HUONG_DAN_TRAIN_LAI.md).

## Bước 0 — Mở PowerShell đúng chỗ

```powershell
cd D:\Project\ScientificProject\Code
powercfg /change standby-timeout-ac 0   # không cho máy ngủ khi đang cắm sạc
```

## Bước 1 — Chạy tiếp TabM (30 đơn vị, ước tính 4–6 giờ với 8 luồng)

```powershell
Start-Process cmd -WorkingDirectory (Get-Location) -ArgumentList '/c start "TabM" /belownormal cmd /k .venv\Scripts\python.exe -X utf8 -m ml.chay_kb1_kb4 --nhom moi --thu-muc ket_qua/giai_doan_1_moi --n-jobs 8 --mo-hinh tabm'
```

- Lệnh mở **cửa sổ riêng tên TabM**, chạy ở mức ưu tiên thấp để máy đỡ lag; cửa sổ PowerShell gốc vẫn dùng được.
- Dòng đầu phải là `Đã đủ: 64/94; cần chạy: 30 đơn vị`. Mỗi đơn vị xong in một dòng `[k/30] … ETA … phút`; dòng đầu tiên xuất hiện sau khoảng 1 giờ — đó là bình thường.
- Vẫn lag: đóng cửa sổ TabM (hoặc Ctrl+C), chạy lại lệnh trên với `--n-jobs 6` hoặc `4` (chậm hơn tương ứng). Không mất phần đã xong; chỉ mất đơn vị đang chạy dở.
- **Không** chạy lệnh thứ hai vào cùng thư mục khi cửa sổ TabM còn chạy.
- Xong khi cửa sổ in `Hoàn tất` (hoặc dòng `[30/30]`). Đóng cửa sổ.

Nếu chạy lại mà báo lỗi «Có N đơn vị CSV không trọn vẹn…» (chỉ xảy ra khi tắt máy đúng lúc đang ghi): sao lưu `ket_qua\giai_doan_1_moi\ket_qua_kb1_kb4.csv`, rồi thêm `--bo-don-vi-do-dang` vào lệnh Bước 1.

## Bước 2 — Kiểm tra đã đủ

```powershell
.venv\Scripts\python.exe -X utf8 -m ml.dong_goi --thu-muc ket_qua/giai_doan_1_moi --chi-tien-do
```

Mọi nhóm, kể cả `moi`, phải đủ. Nhóm nào thiếu: chạy lại đúng lệnh của nhóm đó (xem mục 2 của HUONG_DAN_TRAIN_LAI.md).

## Bước 3 — Bảng, hình, chọn best, đóng gói (~10–30 phút)

```powershell
$R = "ket_qua/giai_doan_1_moi"
.venv\Scripts\python.exe -X utf8 -m ml.so_sanh --thu-muc $R
.venv\Scripts\python.exe -X utf8 -m ml.ve_hinh_ch5 --thu-muc $R --ung-dung
.venv\Scripts\python.exe -X utf8 -m ml.luu_best --thu-muc $R
.venv\Scripts\python.exe -X utf8 -m ml.dong_goi --thu-muc $R --out ket_qua/san_pham_giai_doan_1_moi.zip
```

Xem kết quả (mở bằng Excel):
- `ket_qua\giai_doan_1_moi\best\xep_hang_chung.csv` — dòng 1 là best. Cột `diem` = trung bình MAPE (Csp, Pd) của KB1 và KB2, càng thấp càng tốt. Mốc hiện tại: **SVR C×100 σ1% = 24,61**. TabM thắng khi `diem` của nó nhỏ hơn số này.
- `xep_hang_co_khoang.csv` — best có khoảng tin cậy 95% (ứng viên hiện dẫn: `gp_da_nhiem` 28,29).
- `best_chung.json` ghi mô hình được chọn.

## Bước 4 — Giai đoạn 2 và báo cáo

```powershell
.venv\Scripts\python.exe -X utf8 -m ml.giai_doan_2 tat_ca ket_qua/san_pham_giai_doan_1_moi.zip --thu-muc ket_qua/giai_doan_2_moi --bao-cao ../Report/Report
```

Lệnh thay thư mục `..\Report\Report\ket_qua_ch5\` bằng bảng/hình mới; lời văn Chương 5 cần sửa tay theo bảng mới.

## Bước 5 — Build lại app GCD-Predict với best mới

```powershell
powershell -ExecutionPolicy Bypass -File app\build_exe.ps1 -Best ket_qua\giai_doan_2_moi\best
dist\GCD-Predict\GCD-Predict.exe --tu-kiem
Get-Content dist\GCD-Predict\tu_kiem.txt
```

- `tu_kiem.txt` phải ghi OK cho cả 4 mô hình rồi mới gửi `dist\GCD-Predict_win64.zip`.
- Nếu best mới là TabM/TabPFN/GP đa nhiệm, app sẽ lớn hơn vài trăm MB (kèm torch) — bình thường.
- Nếu best vẫn là SVR/GPR, app giống bản đã bàn giao; có thể giữ bản cũ.

## Bước 6 — Gửi lại để tôi phân tích và viết phần nhận xét

Gửi (hoặc để nguyên trong máy và báo tôi): `ket_qua\giai_doan_1_moi\best\xep_hang_chung.csv`, `xep_hang_co_khoang.csv`, `best_chung.json`, và nội dung `tu_kiem.txt`.
