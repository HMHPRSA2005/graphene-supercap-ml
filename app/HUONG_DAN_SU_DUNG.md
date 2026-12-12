# GCD-Predict — Hướng dẫn sử dụng cho nhóm Vật lý kỹ thuật

Ứng dụng dự đoán tính chất điện hóa của **8 điện cực siêu tụ graphene/hạt nano** tại mức dòng bất kỳ, dựa trên mô hình học máy đã huấn luyện và kiểm tra trên 48 số đo GCD thật (8 điện cực × 6 mức 10/20/50/80/100/200 mA). Không cần cài Python.

## 1. Cài đặt và mở

1. Giải nén `GCD-Predict_win64.zip` vào một thư mục bất kỳ (ví dụ `D:\GCD-Predict`). **Không chạy trực tiếp trong file ZIP.**
2. Mở `GCD-Predict.exe`. Lần đầu có thể mất 10–20 giây; Windows SmartScreen có thể cảnh báo vì ứng dụng chưa ký số → chọn *More info → Run anyway*.
3. Thư mục phải giữ nguyên cấu trúc:

| Thành phần | Vai trò |
|---|---|
| `GCD-Predict.exe` | Chương trình |
| `_internal\` | Thư viện và 48 số đo gốc; không sửa |
| `mo_hinh\best_*.joblib`, `best_*.json` | Mô hình đã huấn luyện; thay khi có bản best mới |
| `HUONG_DAN_SU_DUNG.md` | Tài liệu này |

Yêu cầu: Windows 10/11 64-bit, ~1 GB trống (ZIP ≈ 256 MB, giải nén ~684 MB vì kèm torch/gpytorch cho mô hình có khoảng dự đoán). Không cần mạng, không cần cài Python.

Kiểm tra nhanh sau khi cài trên máy mới: mở PowerShell trong thư mục ứng dụng, chạy `.\GCD-Predict.exe --tu-kiem` (không mở cửa sổ), đợi khoảng 30 giây rồi đọc `tu_kiem.txt` vừa tạo cạnh exe: mọi mô hình phải ghi **OK**. Gửi tệp này cho người bảo trì nếu có dòng **LỖI**.

## 2. Các khái niệm cần biết

| Đại lượng | Đơn vị | Cách tính |
|---|---|---|
| Mật độ dòng J | A/g | Dòng chia khối lượng hoạt chất |
| Dòng I | mA | I = 1000·J·m, m (g) suy từ mức 10 mA của điện cực |
| Điện dung riêng Csp | F/g | **Mô hình dự đoán** |
| Điện thế xả trung bình V̄ | V | **Mô hình dự đoán** |
| Mật độ năng lượng Ed | Wh/kg | Ed = Csp·2,1²/7,2 |
| Mật độ công suất Pd | W/kg | Pd = 1000·J·V̄ |
| Thời gian xả Δt | s | Δt = 3600·Ed/Pd |

Mô hình chỉ học Csp và V̄; Ed, Pd, Δt luôn suy bằng công thức trên nên tự nhất quán vật lý.

Khối lượng hoạt chất khác nhau nên **cùng mA không phải cùng J**. Khối lượng suy ra:

| Điện cực (ratio) | 0,025 | 0,05 | 0,075 | 0,1 | 0,25 | 0,5 | 1 | 1,75 |
|---|---|---|---|---|---|---|---|---|
| m (mg) | 2,6 | 1,2 | 1,8 | 1,1 | 3,1 | 2,9 | 4,2 | 3,0 |
| Miền đo J (A/g) | 3,85–76,9 | 8,33–167 | 5,56–111 | 9,09–182 | 3,23–64,5 | 3,45–69,0 | 2,38–47,6 | 3,33–66,7 |

### Nhãn độ tin cậy trên mỗi dòng kết quả

| Nhãn | Ý nghĩa | Sai số kiểm tra (best_chung) |
|---|---|---|
| **đã đo** | Trùng một mức đã đo; bảng hiện kèm số đo thật để đối chiếu | — |
| **nội suy** | Trong miền đo, giữa hai mức đã đo | MAPE Csp ≈ 9,5 %, Pd ≈ 10,6 % (KB1) |
| **NGOẠI SUY** (tô đỏ) | Ngoài miền đo của điện cực | MAPE Csp ≈ 59 %, Pd ≈ 19 % (KB2) — **chỉ tham khảo định tính** |

MAPE là sai số phần trăm trung bình khi giấu điểm đo thật rồi dự đoán lại (10 seed). Ngoại suy sai số lớn: muốn số liệu tin cậy ngoài miền đo thì phải đo thêm.

## 3. Chọn mô hình (thanh trên cùng)

| Tên trong danh sách | Mô hình | Khi nào dùng | MAPE Csp nội suy / ngoại suy |
|---|---|---|---|
| **Khuyên dùng — SVR (best_chung)** (mặc định) | SVR, dữ liệu ảo cách C ×100 | Dự đoán thông thường; tốt nhất trung bình nội suy + ngoại suy | 9,5 % / 59,3 % |
| **Có khoảng tin cậy 95% — GP đa nhiệm (best_co_khoang)** | GP đa nhiệm (gpytorch, mỗi điện cực là một nhiệm vụ), chỉ học số đo thật (cách A) | Cần dải bất định và đề xuất mức đo tiếp theo; khoảng 95% **chưa hiệu chỉnh** (xem dưới bảng) | 11,65 % / 64,89 % |
| **Tối ưu nội suy (best_KB1)** | SVR cách B | Chỉ nội suy trong miền đo | 9,5 % / — |
| **Tối ưu ngoại suy (best_KB2)** | SVR cách C | Ưu tiên ngoại suy (vẫn sai số lớn) | — / 59,3 % |

Khoảng 95% của best_co_khoang kiểm tra trên điểm giấu: độ phủ chỉ **79 % ở nội suy và 43 % ở ngoại suy** (danh nghĩa 95 %), nghĩa là khoảng **quá hẹp**, chưa hiệu chỉnh. Hãy đọc dải này như dấu hiệu tương đối về mức bất định, không phải bảo đảm 95 %.

Nút **Thông tin mô hình** cho cấu hình và MAPE kiểm tra chính xác của mô hình đang chọn. Đổi mô hình sẽ xóa kết quả đang hiện để tránh nhầm. Trong lúc đang tính, các nút bị khóa; thanh trạng thái dưới cùng báo “Đang tính…”/“Xong”.

## 4. Các màn hình

### Tab 1 — Dự đoán
1. Chọn điện cực.
2. Chọn đơn vị nhập: **I (mA)** hoặc **J (A/g)**.
3. Nhập một hay nhiều giá trị vào ô **Danh sách dòng**: `10; 30; 70` hoặc `10 30 70`. Quy tắc dấu phẩy:
   - Ngăn cách bằng `;` hoặc khoảng trắng; `10, 20` cũng được.
   - Một số có **một** dấu phẩy là số thập phân: `0,5` = 0,5; `1,5; 2` = 1,5 và 2.
   - `10,20,30` (từ hai dấu phẩy trở lên) là ba giá trị 10, 20, 30.
   - Dòng **Đã hiểu: …** dưới ô nhập cho biết ứng dụng đã đọc những giá trị nào; kiểm tra dòng này trước khi dùng kết quả.

   Hoặc bấm **Lưới đầy đủ trong miền đo** để có đường cong mịn (100 điểm + 6 mức đã đo).
4. Bấm **Dự đoán** (hoặc nhấn Enter trong ô nhập; Shift+Enter để xuống dòng).

Rê chuột lên tiêu đề cột để xem giải thích ký hiệu (J*, Δt*, biên 95 %…).

Kết quả: bảng Csp, V̄, Ed, Pd, Δt cho từng mức; đồ thị Csp–J (nền đỏ nhạt = ngoài miền đo) và Ragone (Ed–Pd, thang log; điểm ngoại suy đánh dấu riêng) có dấu × là số đo thật. Ở mức đã đo, bảng có thêm cột số đo thật để đối chiếu. Với best_co_khoang có thêm cột thấp/cao 95 % và dải mờ trên đồ thị; đó là **biên riêng từng đại lượng**, không phải khoảng đồng thời, không có khoảng cho Δt; ở hàng NGOẠI SUY khoảng này chưa được kiểm chứng.

Khung **Cảnh báo và ghi chú** liệt kê mọi lưu ý của lần tính (ngoại suy, giá trị không hợp lệ, mô hình phải khớp lại…).

Khung **Đề xuất mức đo tiếp theo** (chỉ với best_co_khoang): mức dòng 10–200 mA (bước 10) chưa đo mà mô hình kém chắc chắn nhất — đo mức đó giúp mô hình cải thiện nhiều nhất.

**Xuất Excel…** lưu bảng (sheet `du_doan`), thông tin mô hình và giới hạn (`thong_tin`), đề xuất (`de_xuat`), 6 số đo thật (`so_lieu_do`), kèm hai ảnh `<tên>_csp_J.png` và `<tên>_ragone.png` (chân ảnh ghi mô hình và câu giới hạn). Nếu báo không ghi được tệp: đóng tệp đó trong Excel rồi xuất lại.

### Tab 2 — So sánh 8 điện cực
Nhập **Mật độ dòng J (A/g)** rồi bấm **So sánh** → bảng **So sánh tại cùng J** cho 8 điện cực, xếp hạng Csp và Pd (1 = cao nhất; điện cực mà J này nằm ngoài miền đo bị tô đỏ, đánh dấu NGOẠI SUY và không xếp hạng) và biểu đồ cột Csp. Đồ thị Ragone 8 đường trong miền đo, đường chéo đẳng Δt 1/10/100 s; bảng **Ed tại cùng Pd** (5–80 kW/kg, “—” là ngoài miền đo).

### Tab 3 — Chọn theo ứng dụng
- **Phanh tái sinh (Δt ≤ 10 s)**: cần xả nhanh, công suất cao.
- **Nguồn dự phòng (Δt ≥ 100 s)**: cần xả lâu, năng lượng cao.
- Hoặc tự đặt **một** loại điều kiện trong khung **Điều kiện tìm trong miền đo**: chọn Δt (tối thiểu và/hoặc tối đa, s), Pd (tối thiểu, W/kg) hoặc Ed (tối thiểu, Wh/kg), rồi bấm **Tìm mức dòng**.
- Hàng ô **Điện cực** cho bỏ chọn điện cực không quan tâm (mặc định chọn cả 8).

Bảng **Mức dòng thỏa điều kiện**: với mỗi điện cực, khoảng J và I thỏa điều kiện (dấu `;` tách các khoảng rời) và điểm tốt nhất `*` (Ed lớn nhất; khi lọc theo Ed thì Pd lớn nhất). Bảng **Phân vùng mặc định · mốc 10 s và 100 s** chia miền đo mỗi điện cực thành vùng công suất (Δt < 10 s), trung gian, năng lượng (Δt ≥ 100 s); cột Pd của bảng này tính bằng kW/kg. Chỉ xét trong miền đo, không ngoại suy. Mốc 10 s/100 s là quy ước minh họa, không phải tiêu chuẩn ứng dụng.

Mọi bảng đều có nút **Xuất bảng…** (Excel hoặc CSV).

### Tab 4 — Số liệu đo
48 số đo gốc của phòng thí nghiệm, lọc theo điện cực.

### Tab 5 — Hướng dẫn
Tóm tắt công thức, nhãn và giới hạn ngay trong ứng dụng.

## 5. Giới hạn bắt buộc nêu khi dùng số liệu

- Mô hình được **khớp lại trên toàn bộ 48 số đo để sử dụng**; con số trong ứng dụng không phải kết quả kiểm tra. Độ tin cậy xem MAPE ở mục 2.
- Ed/Pd là của **vật liệu điện cực trong hệ ba điện cực, chuẩn hóa theo khối lượng hoạt chất**, không phải siêu tụ đóng gói hoàn chỉnh; chỉ dùng để so sánh và định hướng thí nghiệm.
- Cửa sổ điện áp cố định 2,1 V như thí nghiệm gốc.
- Chỉ dự đoán cho 8 điện cực đã đo; ứng dụng **không** dự đoán tỉ lệ hạt nano/graphene mới và không khẳng định tỉ lệ tối ưu.
- Các điểm bất thường trong số liệu gốc (0,075 ở 200 mA; V̄ thấp ở 0,1 và 1,75 mức 20 mA) được giữ nguyên vì chưa được phòng thí nghiệm xác nhận là lỗi.

## 6. Câu hỏi thường gặp

| Hiện tượng | Xử lý |
|---|---|
| Báo không tìm thấy mô hình | Kiểm tra thư mục `mo_hinh\` cạnh exe có đủ cặp `best_*.joblib` + `best_*.json` |
| Dòng bị tô xám, ô “—” | Mô hình cho giá trị không hợp lệ (≤ 0 hoặc không hữu hạn) ở mức đó; giữ nguyên để minh bạch, không dùng |
| Không có cột 95 % | Mô hình đang chọn (SVR) không có độ bất định; chọn best_co_khoang |
| Chọn GP đa nhiệm rồi mở tab So sánh/Chọn theo ứng dụng, thanh trạng thái “Đang tính…” khoảng 1 phút | Hai tab này tính đường Ragone mịn (2001 điểm × 8 điện cực) bằng GP nên chậm hơn SVR; chỉ lần đầu cho mỗi mô hình, các lần sau dùng bộ nhớ đệm. Chờ đến khi báo “Xong” |
| Cảnh báo khớp lại mô hình | Phiên bản thư viện khác lúc huấn luyện; ứng dụng tự khớp lại từ cấu hình JSON, kết quả vẫn dùng được |
| Báo một số mô hình bị bỏ qua lúc mở | Tệp `best_*.json` tương ứng hỏng/thiếu; chép lại cặp tệp đó từ ZIP gốc. Các mô hình còn lại vẫn dùng được |
| Không ghi được tệp khi xuất | Tệp đang mở trong Excel hoặc thư mục không có quyền ghi; đóng tệp/chọn thư mục khác |

Cập nhật mô hình: sao chép bộ `best_*.joblib`/`best_*.json` mới (từ `ket_qua/.../best/` của Giai đoạn 1) đè vào `mo_hinh\`, rồi mở lại ứng dụng. Chỉ dùng file best do nhóm tự tạo: file `.joblib` có thể thực thi mã khi nạp.

## 7. Dành cho người bảo trì (build lại từ mã nguồn)

Từ thư mục `Code/` trên Windows:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-app.txt
# best_co_khoang hiện là GP đa nhiệm nên cần thêm torch (bản CPU) và gpytorch:
.venv\Scripts\python.exe -m pip install "torch>=2.5" --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -r requirements-moi.txt
.venv\Scripts\python.exe -X utf8 -m app                 # chạy thử từ mã nguồn
.venv\Scripts\python.exe -X utf8 -m app --tu-kiem       # tự kiểm không mở cửa sổ, ghi tu_kiem.txt
powershell -ExecutionPolicy Bypass -File app\build_exe.ps1 -Best ket_qua\giai_doan_2_moi\best   # tạo dist\GCD-Predict_win64.zip
dist\GCD-Predict\GCD-Predict.exe --tu-kiem             # tự kiểm bản đóng gói, đọc dist\GCD-Predict\tu_kiem.txt
```

Phiên bản NumPy/scikit-learn trong `requirements-app.txt` được ghim trùng phiên bản đã lưu trong `best_*.json`; đổi phiên bản thì ứng dụng phải khớp lại mô hình mỗi lần nạp.
