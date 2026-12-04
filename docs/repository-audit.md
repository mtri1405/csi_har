# Kiểm kê repository trước khi chuyển sang ba node

Mốc gốc là `ddfbcfc` trên `main`, với 126 file đã track. Worktree có 6 file source/test/UI đã chỉnh sửa, 33 CSV nghiên cứu bị thiếu và hai script thí nghiệm chưa track. Commit `10f0e1c` giữ các chỉnh sửa cùng hai script thí nghiệm. Cả 33 CSV được khôi phục từ Git và vẫn được track trên branch mới.

| Nhóm | Nội dung và cách lưu |
| --- | --- |
| Source cũ | Firmware AP/STA, bộ thu thụ động, Python, dashboard web, test và script `noise_fix` còn trong commit `10f0e1c`. Branch mới dùng `firmware/esp32-node/`, `har/` và `tests/`. |
| Tài liệu | Giữ LaTeX và hình báo cáo đã track trong `Report_ĐACN_261/`. ZIP báo cáo, PDF tham khảo và `ThamKhao/` giữ tại máy. |
| Dataset | Giữ 33 CSV trong `tools/Data_study_room/`. Giữ tại chỗ dữ liệu chưa track trong `tools/Data/`, CSV thử nghiệm trong `tools/tests/` và hai ZIP `tools/Bathroom.zip`, `tools/Data_study_room.zip`. File thu mới nằm trong `data/sessions/`. |
| Model và đầu ra thí nghiệm | Giữ tại chỗ các file Joblib, NPZ, CSV đặc trưng, metrics, đồ thị và báo cáo cũ trong `tools/noise_fix/` và `tools/reports/`. Model pipeline mới lưu mặc định theo hướng dẫn trong `artifacts/`. |
| Build artifacts | Các thư mục build ESP-IDF, môi trường Python, cache, log và đầu ra LaTeX tiếp tục được bỏ qua. Build cũ giữ tại máy. |
| Credentials | Firmware AP/STA cũ có cặp SSID/mật khẩu thử nghiệm hardcode trong lịch sử. Firmware mới lấy cấu hình từ `menuconfig`; `sdkconfig` và cấu hình riêng từng node được bỏ qua. Cấu hình SDK cũ giữ tại máy và không được đưa vào commit mới. |

Các dữ liệu bị bỏ qua lưu trong workspace hiện tại. Chuyển branch trong cùng workspace vẫn giữ các file này, còn clone ở máy khác chỉ có các file đã track.
