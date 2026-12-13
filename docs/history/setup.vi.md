# Wi-Fi CSI HAR qua USB serial

Hệ thống nhận dạng hoạt động và vùng vị trí bằng ba ESP32. Sender tạo Wi-Fi `Neko_AP` (WPA2, mật khẩu `12345678`, kênh 6) tại `192.168.4.1`. RX1 và RX2 kết nối trực tiếp vào AP với IP tĩnh `192.168.4.2` và `192.168.4.3`. Mỗi 40 ms, Sender gửi một gói UDP unicast đến cổng `3333` của từng RX. Hai RX đo CSI và gửi 128 byte LLTF về laptop bằng **hai cổng USB serial riêng**. Laptop ghép hai luồng, lưu phiên, huấn luyện và dự đoán.

```mermaid
flowchart LR
    TX[ESP32 Sender · SoftAP] -->|UDP, mỗi 40 ms| RX1[ESP32 RX1]
    TX -->|UDP, mỗi 40 ms| RX2[ESP32 RX2]
    RX1 -->|USB serial| PC[Laptop · HAR]
    RX2 -->|USB serial| PC
    PC -->|Máy tính hoặc mạng LAN| WEB[Dashboard]
```

## 1. Chuẩn bị

- Ba board dùng chip **ESP32** và ESP-IDF **6.1**. Firmware mặc định nhắm tới target `esp32`.
- Cáp USB dữ liệu cho RX1/RX2 và cáp nạp firmware cho Sender. Sau khi nạp, Sender chỉ cần nguồn.
- Trong thư mục gốc của dự án, cài thư viện Python:

```powershell
python -m pip install -r requirements.txt
```

Trên Windows, nhấp đúp **open-dashboard.bat** để chạy dashboard và mở trình duyệt mặc định. Giữ cửa sổ lệnh mở. Trên điện thoại cùng Wi-Fi với máy tính, mở địa chỉ `LAN` của Wi-Fi được in trong cửa sổ lệnh, ví dụ `http://192.168.1.20:8000`. Nếu Windows Firewall hỏi, cho phép Python truy cập **mạng riêng (Private)**. Nếu có nhiều địa chỉ, dùng IPv4 của bộ điều hợp Wi-Fi trong `ipconfig`.

Chạy `open-dashboard.bat --port 8080` để đổi cổng. Lệnh `python -m har web` mở dịch vụ cục bộ tại `http://127.0.0.1:8000`.

## 2. Nạp firmware và kiểm tra hai đường thu

1. Nạp từng board từ terminal ESP-IDF bằng `idf.py -C firmware/rx1 -p COM5 flash`. Thay `firmware/rx1` bằng `firmware/rx2` hoặc `firmware/sender` theo vai trò, và thay `COM5` bằng cổng của board tương ứng.
2. Sau khi nạp cả ba, cấp nguồn Sender và giữ hai receiver cắm USB vào laptop. Đóng serial monitor. Chọn đúng cổng riêng cho RX1 và RX2 trên dashboard. Firmware xuất serial ở **115200 baud**.
3. Bấm **Bắt đầu quan sát**. Kiểm tra bộ đếm khung tăng ở cả hai RX, bộ đếm bỏ mẫu do queue đầy và biểu đồ biên độ. Chọn RX để xem 51 sóng mang con, RSSI và kênh. Bấm **Dừng** trước khi chuyển sang thu.

Nếu dashboard phát hiện cổng đang gửi sai vai trò, đổi lựa chọn cổng hoặc nạp lại đúng vai trò. Nếu thiếu khung, kiểm tra Sender đã bật AP và log của RX có thông báo kết nối với đúng IP và nhận UDP trên cổng `3333`. Khi dashboard đã nhả cổng, có thể xem RX2 trên COM6 bằng `idf.py -C firmware/rx2 -p COM6 monitor` từ thư mục gốc trong terminal ESP-IDF. Khung của RX2 bắt đầu bằng `CSI1,2,`.

## 3. Thu dữ liệu có nhãn

Đặt Sender, RX1 và RX2 cố định cho cả đợt thu. Đánh dấu các vùng trong phần không gian giữa Sender và hai receiver, ví dụ `near-tx`, `middle`, `near-rx`. Trên web, **Thu dữ liệu** cho phép chọn hoạt động, vùng tùy chọn, thời lượng và tên phiên. Nếu để trống tên, web đặt theo `hoat-dong[--vung]--thoi-gian-UTC.jsonl`.

| Hoạt động chi tiết | Nhóm |
| --- | --- |
| `empty` | `empty` · vùng trống |
| `standing`, `sitting`, `laying` | `idle` · tư thế tĩnh |
| `walking`, `jumping` | `movement` · di chuyển |

- Thu một hoạt động cho mỗi phiên và để trống vùng với `empty`. Các phiên `falling` đã thu vẫn giữ nhãn cũ.
- Khi thu cho định vị, giữ hoạt động tương đương giữa các vùng và giữ đối tượng trong vùng đã chọn. Ví dụ, thu `standing` ở cả ba vùng trong các phiên riêng.
- Sau khi dừng, xem số khung và số cửa sổ 2 giây hợp lệ. Thu lại phiên có 0 cửa sổ hợp lệ trước khi đưa vào huấn luyện.

## 4. Huấn luyện và dự đoán trên web

1. Trong **Huấn luyện**, chọn **Nhóm**, **Hoạt động chi tiết** hoặc **Vùng vị trí**. Chọn các phiên và bấm huấn luyện. Cần ít nhất hai lớp và hai phiên độc lập cho mỗi lớp của mục tiêu đã chọn. Thu thêm phiên độc lập để đánh giá trong điều kiện khác nhau.
2. Web giữ riêng các phiên đánh giá, trả balanced accuracy và ma trận nhầm lẫn, rồi lưu mô hình huấn luyện lại trên dữ liệu đã chọn. Tên mặc định có dạng `muc-tieu--thoi-gian-UTC.joblib`.
3. Trong **Dự đoán trực tiếp**, giữ khu vực đo trống (`empty`) trong 8 giây đầu. Dashboard đếm ngược và bắt đầu lấy cửa sổ dự đoán sau khi hiệu chỉnh. Huấn luyện lại với các phiên `empty` để mô hình có mốc bù lệch RSSI và biên độ CSI. Với mục tiêu vùng vị trí, phiên `empty` chỉ dùng làm mốc hiệu chỉnh. Mô hình chưa có mốc vẫn chờ đủ 8 giây và kiểm tra tín hiệu từ hai RX. Chỉ dùng tệp Joblib từ nguồn bạn tin cậy.

## Dữ liệu và cấu trúc dự án

| Đường dẫn | Nội dung |
| --- | --- |
| `firmware/sender/`, `firmware/rx1/`, `firmware/rx2/` | Ba dự án ESP-IDF riêng, mỗi thiết bị có một file C và thư mục build riêng |
| `har/serial_link.py` | Giải mã hai luồng USB, kiểm tra vai trò và đóng dấu thời gian trên laptop |
| `har/web_assets/`, `har/web.py` | Nạp firmware, quan sát, thu, huấn luyện và dự đoán |
| `har/sessions.py`, `har/pipeline.py`, `har/training.py` | Đọc/ghi JSONL, tạo cửa sổ LLTF và huấn luyện |
| `data/sessions/serial/`, `artifacts/serial/` | Phiên và mô hình dùng cho thiết kế serial |
| `data/sessions/*.jsonl` | Phiên UDP trước đây, giữ để đối chiếu |

Mỗi phiên serial có header `csi-har-serial-v1` gồm nhãn chi tiết, nhóm, vùng và mốc bắt đầu. Mỗi dòng mẫu giữ thời điểm nhận theo đồng hồ laptop, khung CSI mã hóa hex (vai trò RX, boot ID, sequence, thời điểm đo theo đồng hồ RX, RSSI, kênh và 128 byte LLTF) và bộ đếm bỏ mẫu do queue đầy. Dòng cuối có mốc đóng phiên. Hai luồng được đưa lên cùng lưới 25 Hz theo **thời điểm nhận serial trên laptop**; độ trễ USB có thể làm lệch thời điểm này so với thời điểm RF.

Firmware tham khảo cấu hình AP, STA và UDP từ `csi_send` và `csi_recv` trên nhánh `main`. Các receiver lấy phần LLTF từ khung HT20 của Sender và giữ định dạng serial `CSI1`.
