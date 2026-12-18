# Pig Behavior

Mã nguồn và dữ liệu mẫu dùng để trình bày kết quả nghiên cứu theo dõi cá thể và nhận diện hành vi lợn.

## Chạy ghép hai camera

Dùng Python 3.13 trên Ubuntu, có phông Liberation Sans hoặc DejaVu Sans. Có thể dùng CPU.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/fuse_pose_bev.py --output outputs/preview
```

Hai đoạn trong `samples/` đã khử méo, lấy từ giây 0 của camera trước và giây 12 của camera sau. Mỗi đoạn dài 4 giây, lấy 2 hình/giây. Hai đoạn đã đồng bộ nên độ lệch khi đọc mẫu là 0 giây. Cấu hình chiếu chỉ áp dụng cho cặp mẫu này.

YOLOv8n-pose ước lượng 17 điểm khớp. Chương trình lọc phát hiện trùng, gán ID từng góc, chiếu vị trí xuống mặt sàn rồi ghép ID giữa hai góc. Tọa độ 0–1 là tọa độ tương đối.

Mở `outputs/preview/fusion_pose_bev.mp4` để xem kết quả. `theo_khung.csv` thống kê từng cặp khung và `vi_tri_bev.jsonl` lưu tọa độ từng ID. Khi chạy lại, chọn thư mục đầu ra mới. Chạy `.venv/bin/python scripts/verify_pose_bev_tracking.py` để kiểm tra bộ lọc và bộ theo dõi.

Video tại chuồng do anh Phạm Quang Vũ cung cấp cho nghiên cứu. Mẫu đã được cắt và mã hóa lại để thử quy trình, không dùng để tính lại số liệu toàn phiên. Thư viện và mô hình dùng [Ultralytics YOLO](https://www.ultralytics.com/license).
