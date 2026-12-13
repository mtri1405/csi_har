# Thử nghiệm Random Forest với CSI đã lọc

Thử nghiệm dùng các tệp `empty`, `standing` và `walking` trong `data/study_room`. Mỗi tệp là một bản ghi của một điểm thu. Mô hình thử nghiệm dùng các đặc trưng biên độ cùng dạng với HAR hiện tại cho một điểm thu.

## Chạy lại

Từ thư mục gốc của dự án:

```powershell
python -m pip install -r experiments/filters/requirements.txt
python experiments/filters/train.py
```

Có thể truyền `--data` để chọn thư mục chứa ba lớp và `--output` để chọn thư mục kết quả.

## Thiết lập

- Bỏ gói thiếu CSI hợp lệ hoặc có bin bằng 0 khiến pha không xác định. Với các gói trùng thời điểm, lấy gói hợp lệ đầu tiên. Nội suy lên lưới 25 Hz và tách chuỗi tại khoảng mất gói lớn hơn 200 ms.
- Tính PhaseFi trên từng gói trước nội suy. Áp dụng Hampel 11 mẫu và DWT `sym4` mức 4 trên bộ đệm 112 mẫu kết thúc ở cuối cửa sổ đang phân loại. Tính đặc trưng trên 50 mẫu cuối và dịch 25 mẫu mỗi lần. Cả ba biến thể dùng cùng các cửa sổ.
- Baseline dùng biên độ chưa lọc và RSSI. Biến thể thứ hai dùng biên độ đã lọc và RSSI. Biến thể thứ ba thêm độ lệch chuẩn và trung bình biến thiên tuyệt đối của pha đã xử lý trên từng sóng mang con.
- Chia phân tầng 5 fold theo tệp ghi với seed 42. Mọi cửa sổ của một tệp thuộc cùng một fold. Balanced accuracy, macro F1 và ma trận nhầm lẫn được tính từ các dự đoán trên fold kiểm tra. Sau đánh giá, mỗi mô hình xuất ra được huấn luyện lại trên toàn bộ 33 tệp.

## Đầu ra

Lần chạy mặc định đánh giá 665 cửa sổ từ 33 bản ghi.

| Biến thể | Balanced accuracy | Macro F1 | Recall empty | Recall standing | Recall walking |
|---|---:|---:|---:|---:|---:|
| Baseline biên độ | 79,71% | 79,39% | 80,00% | 78,10% | 81,04% |
| Biên độ đã lọc | 81,37% | 80,91% | 85,56% | 78,47% | 80,09% |
| Biên độ đã lọc + pha | **82,89%** | **82,62%** | 85,56% | 80,66% | 82,46% |

| Tệp trong `results` | Nội dung |
|---|---|
| `metrics.json` | Chỉ số tổng hợp, recall theo lớp, số cửa sổ, số gói bị bỏ và danh sách tệp kiểm tra cho từng fold |
| `confusion_matrices.png` | Ba ma trận nhầm lẫn dùng cùng thang màu |
| `baseline.joblib`, `filtered_amplitude.joblib`, `filtered_amplitude_phase.joblib` | Mô hình thử nghiệm đã fit toàn bộ dữ liệu, kèm cấu hình trích đặc trưng |

Kết quả đo khả năng phân loại bản ghi khác trong cùng bộ dữ liệu phòng học. Script này chạy ngoại tuyến với CSV một điểm thu. Khi tích hợp trực tiếp, cần dùng bộ đệm tương ứng và xử lý thời điểm của các mẫu nội suy trước khi phát dự đoán.
