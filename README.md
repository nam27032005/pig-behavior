# Pig Behavior

Mã nguồn và dữ liệu mẫu dùng để trình bày kết quả nghiên cứu theo dõi cá thể và nhận diện hành vi lợn.

## Xem bản ghi hai camera

Từ thư mục gốc của repo, chạy `python3 demo/serve.py` và mở [http://127.0.0.1:8000](http://127.0.0.1:8000). Nếu cổng đang bận, thêm `--port 8001` và mở cổng 8001. Trình duyệt cần hỗ trợ MP4/H.264. Phần trình chiếu chỉ cần Python 3, không cần cài thư viện học máy.

Chọn mốc **00:13**, **01:00** hoặc **01:52** để đối chiếu hai góc quay với vị trí và ID trên bản đồ. Bản ghi đã xử lý gồm 248 cặp khung hình. Số ID quan sát được có thể khác số lợn thực tế. Video tại chuồng do anh Phạm Quang Vũ cung cấp cho nghiên cứu.

Giao diện sử dụng [Bricolage Grotesque](demo/media/OFL-bricolage.txt) và các thành phần [Lucian UX/UI](https://lucianlabs.dev/uxui-prompt/) của Seokwoooo theo giấy phép MIT.

## Xem dự đoán hành vi

Trong **Hành vi**, chọn **Mẫu 01** hoặc **Mẫu 02**. Mỗi đoạn gồm 60 ảnh kiểm định kèm kết quả YOLOv8n tính sẵn. Có thể phát, tua, ẩn khung và xem số phát hiện theo lớp ở từng ảnh. Sáu nhãn là `lying`, `standing`, `moving`, `eating`, `drinking` và `exploring`. Kết quả thuộc từng khung hình của một camera, độc lập với ID trên bản đồ.

Nguồn mẫu là [Edinburgh Pig Behaviour Video Dataset](https://homepages.inf.ed.ac.uk/rbf/PIGDATA/) của University of Edinburgh và SRUC. Chỉ sử dụng cho nghiên cứu phi thương mại theo điều kiện của bộ dữ liệu.

## Thử ảnh hoặc video riêng

Dừng máy chủ bằng Ctrl+C nếu đang chạy. Trên Ubuntu với Python 3.13, cài môi trường CPU một lần rồi mở lại máy chủ.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python demo/serve.py
```

Chọn **Hành vi → Tệp riêng** rồi mở ảnh JPG, PNG, WebP hoặc video MP4, WebM. Trình duyệt gửi từng khung JPEG đến `/api/behavior` trên máy này. Máy chủ không lưu tệp. Mô hình [Ultralytics YOLOv8n](https://www.ultralytics.com/license) dùng ngưỡng tin cậy 0,25. Tốc độ tùy CPU. Mô hình được huấn luyện trên Edinburgh và có thể nhầm đứng với di chuyển khi đổi góc quay.

## Chạy ghép hai camera

Dùng môi trường đã cài ở trên và phông Liberation Sans hoặc DejaVu Sans. Chạy lệnh này trong cửa sổ dòng lệnh khác, từ thư mục gốc của repo.

```bash
.venv/bin/python scripts/fuse_pose_bev.py --output outputs/preview
```

Hai đoạn trong `samples/` đã khử méo, lấy từ giây 0 của camera trước và giây 12 của camera sau. Mỗi đoạn dài 4 giây, lấy 2 hình/giây. Hai đoạn đã đồng bộ nên độ lệch khi đọc mẫu là 0 giây. Cấu hình chiếu chỉ áp dụng cho cặp mẫu này.

YOLOv8n-pose ước lượng 17 điểm khớp. Chương trình lọc phát hiện trùng, gán ID từng góc, chiếu vị trí xuống mặt sàn rồi ghép ID giữa hai góc. Tọa độ 0–1 là tọa độ tương đối.

Mở `outputs/preview/fusion_pose_bev.mp4` để xem kết quả. `theo_khung.csv` thống kê từng cặp khung và `vi_tri_bev.jsonl` lưu tọa độ từng ID. Khi chạy lại, chọn thư mục đầu ra mới. Chạy `.venv/bin/python scripts/verify_pose_bev_tracking.py` để kiểm tra bộ lọc và bộ theo dõi.

Mẫu đã được cắt và mã hóa lại để thử quy trình, không dùng để tính lại số liệu toàn phiên. Thư viện và mô hình dùng [Ultralytics YOLO](https://www.ultralytics.com/license).

## Các nhánh

`main` tích hợp cả bốn tính năng. Ba nhánh web phát triển lần lượt trên cùng giao diện. Nhánh ghép ID chạy độc lập bằng dòng lệnh.

| Nhánh | Tính năng |
| --- | --- |
| `feature/two-camera-web` | Phát bản ghi hai camera và xem số ID theo mốc thời gian |
| `feature/behavior-samples` | Xem dự đoán và đếm theo lớp trên hai đoạn Edinburgh |
| `feature/local-inference` | Chạy YOLOv8n trên ảnh hoặc video tự chọn qua localhost |
| `feature/pose-fusion` | Chạy YOLOv8n-pose, theo dõi và ghép ID trên bản đồ BEV từ hai đoạn mẫu |
