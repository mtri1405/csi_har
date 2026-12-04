# Nhận dạng hoạt động bằng Wi-Fi CSI với ba ESP32

Ba ESP32 NodeMCU (ESP32 cổ điển) kết nối cùng router 2,4 GHz ở băng thông 20 MHz. Mỗi node ping gateway mỗi 40 ms (25 Hz danh định) để tạo lưu lượng xuống và gửi LLTF CSI nhận từ các khung unicast từ AP về laptop qua UDP. Laptop đồng bộ thời gian, ghép cửa sổ của cả ba node và chạy mô hình HAR.

```text
ESP32 #1 ─┐
ESP32 #2 ─┼─ Wi-Fi 2,4 GHz ─ Router ─ LAN ─ Laptop :5005
ESP32 #3 ─┘           ICMP             CSI UDP + đồng bộ đồng hồ
```

| Đường dẫn | Nội dung |
| --- | --- |
| `firmware/esp32-node/` | Một firmware ESP-IDF với cấu hình riêng cho ID 1, 2, 3 |
| `har/` | Giao thức UDP, thu phiên, xử lý LLTF, tạo cửa sổ, huấn luyện và dự đoán |
| `tests/` | Kiểm thử gói tin, UDP loopback, đồng bộ và pipeline |
| `tools/Data_study_room/` | 33 CSV nghiên cứu gốc, giữ schema đo trước đây |
| `Report_ĐACN_261/` | Báo cáo LaTeX và hình nghiên cứu |
| `docs/repository-audit.md` | Phân loại nội dung và vị trí dữ liệu được giữ |

## 1. Cấu hình router và flash ba node

Cho laptop và ba ESP32 vào cùng mạng LAN. Đặt router ở 2,4 GHz, băng thông 20 MHz, dùng cùng BSSID cho ba node và cho phép ping gateway. Tắt client isolation trên mạng thu và cho phép UDP cổng 5005 đến laptop. Dùng IP laptop ổn định trong các phiên đo.

Mở terminal ESP-IDF 6.1 tại root. Ví dụ PowerShell cho node 1:

```powershell
$node = 1
$config = Join-Path (Get-Location) "firmware/esp32-node/sdkconfig.node$node"
idf.py -C firmware/esp32-node -B "build-node$node" -D "SDKCONFIG=$config" menuconfig
idf.py -C firmware/esp32-node -B "build-node$node" -D "SDKCONFIG=$config" -p COM3 flash monitor
```

Trong **CSI Wi-Fi collector**, điền SSID, mật khẩu, IP laptop, cổng UDP và **Node ID = 1**. Lặp lại cho ID 2, 3 với cổng COM của từng board. Mỗi node lưu cấu hình và build riêng. Kết thúc monitor bằng `Ctrl+]`.

## 2. Thu dữ liệu có nhãn

Dùng Python 3.10 trở lên từ root. Đặt ba node ở các vị trí cố định trong mỗi đợt thu. Thu từng hoạt động riêng, mỗi lớp có ít nhất hai phiên độc lập để chia tập theo phiên. Có thể bỏ `--seconds` và dùng `Ctrl+C` để kết thúc phiên.

```powershell
python -m pip install -r requirements.txt
python -m har record --label empty --seconds 30 --output data/sessions/empty-01.jsonl
python -m har record --label empty --seconds 30 --output data/sessions/empty-02.jsonl
python -m har record --label walking --seconds 30 --output data/sessions/walking-01.jsonl
python -m har record --label walking --seconds 30 --output data/sessions/walking-02.jsonl
```

Dùng `--bind` để chọn IP lắng nghe khi cần và `--port` nếu đã cấu hình cổng khác cho firmware. File phiên ghi timestamp đơn điệu của laptop, timestamp đã căn chỉnh và gói CSI gốc sau khi node đồng bộ. Mỗi lần thu dùng tên file mới. CSV đơn node cũ giữ nguyên để tái lập nghiên cứu trước đây.

## 3. Huấn luyện và dự đoán trực tiếp

```powershell
$sessions = (Get-ChildItem data/sessions/*.jsonl).FullName
python -m har train --output artifacts/har.joblib $sessions
python -m har predict --model artifacts/har.joblib
python -m unittest discover -s tests -v
```

Lệnh huấn luyện in balanced accuracy và confusion matrix trên các phiên giữ lại, sau đó fit model triển khai với toàn bộ phiên. Dùng tên output mới cho mỗi model và chỉ load file Joblib từ nguồn bạn tin cậy. Dự đoán in một dòng JSON cho mỗi cửa sổ hợp lệ gồm thời điểm bắt đầu theo đồng hồ đơn điệu laptop, nhãn và xác suất lớp ước tính.

## Pipeline và định dạng gói

- Firmware thu đúng 128 byte LLTF HT20. Timestamp lấy từ `esp_timer_get_time()` tại callback. Khung từ AP tới node có thể bao gồm lưu lượng unicast ngoài phản hồi ping, nên 25 Hz là nhịp phát probe. Tốc độ CSI đo được phụ thuộc router và mất gói.
- Laptop gửi probe đồng hồ mỗi giây trên cùng socket UDP. Mỗi mẫu đồng bộ dùng bốn dấu thời gian để tính offset và RTT. Chọn mẫu RTT thấp nhất trong 10 giây, bỏ gói quá trễ 200 ms và làm mới đồng hồ khi node khởi động lại.
- Chuyển IQ thành biên độ ở 51 subcarrier, bỏ DC, guard và subcarrier +1 để tránh hai cặp IQ đầu bị lỗi trên ESP32. Trên lưới chung 40 ms, ghép các mẫu theo thứ tự trong phạm vi 30 ms quanh tâm mỗi ô và dùng mỗi mẫu tối đa một lần trong cửa sổ.
- Cửa sổ dài 2 giây, trượt 1 giây, cần ít nhất 40/50 ô mỗi node, tối đa 4 ô thiếu liên tiếp, một kênh Wi-Fi chung và một boot ID cho mỗi node. Nội suy các ô thiếu ngắn. Ghép RSSI, thống kê biên độ và biến thiên theo node với tương quan chuyển động giữa từng cặp node. Train và predict dùng chung bộ trích đặc trưng.

Các số đa byte trong UDP dùng network byte order. `HCS1` mang ID, boot ID, số thứ tự (uint32), timestamp µs (uint64), RSSI (int8), cờ first word, kênh, byte dự trữ (uint8) và 128 byte IQ. `HSQ1` mang nonce uint32. `HSR1` mang ID, boot ID, nonce (uint32) và hai timestamp µs nhận/gửi (uint64).

Tham chiếu định dạng LLTF và giới hạn phần cứng. [Espressif ESP32 Wi-Fi CSI](https://docs.espressif.com/projects/esp-idf/en/v5.4.2/esp32/api-guides/wifi.html#wi-fi-channel-state-information).
