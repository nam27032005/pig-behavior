# Pig Behavior

Mã nguồn và dữ liệu mẫu dùng để trình bày kết quả nghiên cứu theo dõi cá thể và nhận diện hành vi lợn.

## Xem bản ghi hai camera

Từ thư mục gốc của repo, chạy `python3 demo/serve.py` và mở [http://127.0.0.1:8000](http://127.0.0.1:8000). Nếu cổng đang bận, thêm `--port 8001` và mở cổng 8001. Trình duyệt cần hỗ trợ MP4/H.264. Phần trình chiếu chỉ cần Python 3, không cần cài thư viện học máy.

Chọn mốc **00:13**, **01:00** hoặc **01:52** để đối chiếu hai góc quay với vị trí và ID trên bản đồ. Bản ghi đã xử lý gồm 248 cặp khung hình. Số ID quan sát được có thể khác số lợn thực tế. Video tại chuồng do anh Phạm Quang Vũ cung cấp cho nghiên cứu.

Giao diện sử dụng [Bricolage Grotesque](demo/media/OFL-bricolage.txt) và các thành phần [Lucian UX/UI](https://lucianlabs.dev/uxui-prompt/) của Seokwoooo theo giấy phép MIT.

## Xem dự đoán hành vi

Trong **Hành vi**, chọn **Mẫu 01** hoặc **Mẫu 02**. Mỗi đoạn gồm 60 ảnh kiểm định kèm kết quả YOLOv8n tính sẵn. Có thể phát, tua, ẩn khung và xem số phát hiện theo lớp ở từng ảnh. Sáu nhãn là `lying`, `standing`, `moving`, `eating`, `drinking` và `exploring`. Kết quả thuộc từng khung hình của một camera, độc lập với ID trên bản đồ.

Nguồn mẫu là [Edinburgh Pig Behaviour Video Dataset](https://homepages.inf.ed.ac.uk/rbf/PIGDATA/) của University of Edinburgh và SRUC. Chỉ sử dụng cho nghiên cứu phi thương mại theo điều kiện của bộ dữ liệu.
