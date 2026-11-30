# Thu Wi-Fi CSI bằng một ESP32 và router

ESP32 kết nối vào Wi-Fi 2.4 GHz ở chế độ STA và lấy IP qua DHCP. Khi có IP, ESP32 gửi ICMP Echo Request định kỳ tới gateway IPv4 do DHCP cấp. Driver Wi-Fi đo CSI từ những frame nhận được. Firmware lọc theo BSSID của AP đang kết nối và MAC đích của ESP32, rồi xuất dữ liệu qua UART. Khi Wi-Fi ngắt, ESP32 dừng ping và thử kết nối lại.

## Cấu hình và chạy

Mở terminal ESP-IDF 6.1 tại thư mục `passive_recv`.

```powershell
idf.py menuconfig
```

Trong **CSI Wi-Fi collector**, nhập **Wi-Fi SSID**, **Wi-Fi password** và **Gateway ping rate (Hz)**. Giá trị mặc định là 20 Hz, tương ứng 50 ms giữa hai lần ping. Cấu hình được lưu trong `sdkconfig` cục bộ và được biên dịch vào firmware. Đổi mạng hoặc tần số cần build và flash lại.

```powershell
idf.py build
idf.py -p COM8 flash monitor
```

Thay `COM8` bằng cổng của board. UART mặc định là 2.000.000 baud. Kiểm tra log có địa chỉ IPv4, kênh Wi-Fi, dòng `Pinging gateway` và các dòng `CSI_DATA`.

## Đọc dữ liệu

- Tần số cấu hình là nhịp ping mục tiêu, được làm tròn theo tick FreeRTOS. Dòng `Pinging gateway` in chu kỳ đã chọn.
- Gateway cần trả lời ICMP để tạo lưu lượng phản hồi đều đặn. CSI cũng có thể đến từ các frame unicast khác của AP. Đo tần số CSI thực tế bằng chênh lệch thời gian giữa các mẫu.
- CSV giữ các cột của bộ thu cũ. Kiểm tra `sig`, `len`, `cwb`, `second_channel` và `stbc` trước khi dùng dữ liệu. Pipeline HT20 hiện lọc theo `sig=1`, `len=256` và `cwb=second_channel=stbc=0`. Nếu router chủ yếu cho mẫu legacy `sig=0`, `len=128`, cần tiền xử lý và đánh giá lại model cho định dạng đó.
