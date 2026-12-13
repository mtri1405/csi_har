# Thử nghiệm tiền xử lý CSI

Tệp mặc định là `walking_1795868273371812200.csv` trong `data/study_room/walking`. Bản ghi dùng kênh 6, độ rộng 20 MHz. Script đọc khối LLTF đầu tiên theo thứ tự byte phần ảo rồi phần thực. Nó chọn 51 sóng mang con từ −26 đến −1 và +2 đến +26, bỏ DC, các sóng mang bảo vệ và bin +1 có thể chứa byte không hợp lệ. [Định dạng CSI của ESP32](https://docs.espressif.com/projects/esp-idf/en/v5.5.4/esp32/api-guides/wifi.html#wi-fi-channel-state-information)

## Chạy lại

Từ thư mục gốc của dự án, dùng Python trong môi trường đã kích hoạt:

```powershell
python -m pip install -r experiments/signal/requirements.txt
python experiments/signal/csi_demo.py
```

Có thể truyền đường dẫn một tệp CSV HT20 cùng định dạng, `--level 3` đến `--level 5` và `--output` để chọn thư mục kết quả. Script giới hạn mức DWT theo độ dài chuỗi và ghi mức thực tế vào `summary.json`.

## Xử lý và đọc biểu đồ

1. **PhaseFi.** Unwrap pha theo thứ tự sóng mang con trong từng gói, sau đó trừ `k*m + b` theo công thức đã nêu. Hai đầu sau bước này phải bằng nhau. Do tập bin hơi bất đối xứng, trung bình của pha đã xử lý có thể khác 0. [Wang và cộng sự, 2016](https://www.eng.auburn.edu/~szm0001/papers/IoT-0845-2016.final.pdf#page=3)
2. **Hampel.** Chạy riêng trên chuỗi thời gian của từng bin, cho cả pha đã qua PhaseFi và biên độ. Dùng cửa sổ 11 gói, ngưỡng 3 lần MAD đã nhân 1,4826. Giữ nguyên 5 gói đầu và cuối vì thiếu cửa sổ đối xứng đầy đủ. Khi MAD bằng 0, mọi mẫu khác trung vị trong cửa sổ đều bị đánh dấu theo bất đẳng thức đã nêu.
3. **DWT.** Dùng `sym4` mức 4 mặc định, mở rộng đối xứng ở biên. Ước lượng độ nhiễu theo MAD của hệ số chi tiết mức mịn nhất, dùng ngưỡng phổ quát riêng cho từng bin, áp ngưỡng mềm lên hệ số chi tiết và tái tạo bằng IDWT. Bộ lọc chạy theo thứ tự gói thu, với khoảng cách gói thực tế được thống kê trong `summary.json`.

| Tệp trong `results` | Nội dung |
|---|---|
| `01_phase_sanitization.png` | Pha gốc, pha unwrap và pha sau PhaseFi của gói giữa bản ghi |
| `02_phase_over_packets.png` | Pha ở ba bin đại diện qua PhaseFi, Hampel và DWT |
| `03_amplitude_over_packets.png` | Biên độ ở ba bin đại diện trước và sau lọc |
| `04_csi_heatmaps.png` | Biến thiên pha và biên độ theo gói và bin, dùng chung thang màu cho mỗi cặp so sánh |
| `stages.npz` | Ma trận từng bước, mặt nạ Hampel, thời điểm thu và chỉ số bin |
| `summary.json` | Số gói, thời lượng, khoảng cách giữa gói, số điểm Hampel và sai số hai đầu pha |

Chấm đỏ đánh dấu giá trị trước khi Hampel thay thế. Heatmap giới hạn thang màu theo phân vị 2–98 để dễ quan sát biến thiên. Đây là kết quả minh họa trên một bản ghi. Mức làm trơn có thể ảnh hưởng cả nhiễu lẫn biến thiên do chuyển động.
