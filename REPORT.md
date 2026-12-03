# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (giữ cố định xuyên suốt `baseline`, `round0`, `round1` và `round2`; cấu hình train 50 epoch, `imgsz=640`, `freeze=23`).
- **Số ảnh test và số box theo từng lớp:** 30 ảnh cố định (từ 3 đoạn ghi), tổng cộng 105 box: `car` = 81, `truck` = 13, `pedestrian` = 11.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Dùng `python tools/al.py init --seed 42` để chọn ngẫu nhiên có kiểm soát 20 ảnh trải đều qua các đoạn ghi trong pool và đảm bảo hai ảnh cùng đoạn ghi cách nhau ít nhất 3 giây. Cách chọn này giúp tập train ban đầu đa dạng bối cảnh (góc đường, ánh sáng, mật độ xe) và tránh trùng lặp khung hình liên tiếp.
- **Quy ước tôi tự thêm khi gán nhãn:** Với xe nhà di động (RV / motorhome thân hộp lớn trên khung gầm xe tải, ví dụ trong `d19_272.jpg`), do không liệt kê trực tiếp trong bảng guideline, tôi quy ước gán `truck` (xe chuyên dụng thân hộp lớn) và áp dụng nhất quán cho toàn bộ các ảnh tương tự.

## 2. Kết quả từng phase

Bảng tổng hợp từ `results/summary.md` (tạo bằng `python tools/al.py summary`):

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.671 | 0.827 | 0.771 | 0.798 | 0.888 | 0.330 | 0.794 |
| round0 | 20 | 0.694 | 0.867 | 0.810 | 0.837 | 0.916 | 0.368 | 0.798 |
| round1 | 35 | 0.716 | 0.827 | 0.867 | 0.847 | 0.951 | 0.388 | 0.808 |
| round2 | 50 | 0.762 | 0.804 | 0.857 | 0.829 | 0.940 | 0.543 | 0.803 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 43 / 18 / 0 / 6 / 8 | `d19_060.jpg` (uncertainty `0.977`): ngược sáng mạnh, chính giữa có rơ-moóc khung lưới đen che khuất xe kéo (không được gán) và phía bên trái có xe bán tải, xe con, xe tải chồng lấn nhau. |
| round2 | 15 / 15 | 41 / 1 / 2 / 5 / 6 | `d19_129.jpg` (uncertainty `0.754`): dãy xe đỗ nối đuôi chồng lấn trong bóng râm ngược sáng, gồm bán tải tối màu kèm khối hàng cao sau thùng và xe bị cắt ở mép trái ảnh. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** Sau 2 vòng active learning (50 ảnh train ở `round2`), `mAP50` tăng liên tục từ `0.671` (baseline) lên `0.762` (+0.091) và `Recall` tăng mạnh từ `0.771` lên `0.857` (+0.086). Theo từng lớp:
  - `car`: AP50 tăng từ `0.888` lên `0.940` (+0.052; cao nhất đạt `0.951` ở `round1`).
  - `truck`: AP50 tăng từ `0.330` lên `0.543` (+0.213).
  - `pedestrian`: AP50 tăng nhẹ từ `0.794` lên `0.803` (+0.009).
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **Cải thiện nhiều nhất:** `truck` (+0.213 AP50 từ `0.330` lên `0.543`), đặc biệt nhảy vọt từ `0.388` (`round1`) lên `0.543` (`round2`). Nguyên nhân là ở `round0` (4 box) và `round1` (2 box) có rất ít mẫu `truck`, nhưng sang `round2` cơ chế chọn ảnh bất định đã gom thêm được tới 10 box `truck`, giúp model học rõ hơn ranh giới `truck` theo guideline.
  - **Kém nhất:** Vẫn là `truck` (`0.543` so với `0.940` của `car` và `0.803` của `pedestrian`), vì tổng số mẫu train của `truck` vẫn ít nhất (chỉ 16 box trên cả 50 ảnh), hình dáng lại rất đa dạng (box truck, van giao hàng thân kín, pickup thùng chuyên dụng, RV) và dễ bị nhầm với `car` do trọng số COCO gốc có định nghĩa lớp khác với guideline bài lab.
- **Lỗi theo ID ảnh (trên `round2`, đối chiếu `results/round2/test_predictions.csv` và `results/round2/preview.jpg`):**
  - **Ví dụ bỏ sót (FN):** Trong `d19_123.jpg`, model bỏ sót 1 xe `car` ở xa (chiều cao box khoảng 17 px, sát ngưỡng tối thiểu 16 px) nằm trong vùng bóng cây tối. Giả thuyết: đối tượng quá nhỏ, độ tương phản thấp với nền râm nên độ tin cậy dự đoán rơi dưới ngưỡng 0.25. Ngoài ra ở `d19_024.jpg`, model cũng bỏ sót 1 `pedestrian` cao 18 px đứng sát mép trái trong bóng tối.
  - **Ví dụ nhận nhầm (FP):** Trong `d19_024.jpg`, model dự đoán nhầm các xe van giao hàng thân kín màu trắng thành `car` với độ tin cậy cao (`0.74` và `0.72`), trong khi theo guideline van chở hàng thân kín là `truck` (tạo đồng thời FP cho `car` và FN cho `truck`). Tương tự ở `d19_272.jpg`, model dự đoán nhầm `car` (`conf = 0.65`) cho xe chuyên dụng/RV có dáng đầu xe giống xe con và bị che một phần phía trước. Giả thuyết: dữ liệu train còn ít ví dụ van thân kín và xe chuyên dụng nên model vẫn chịu ảnh hưởng mạnh từ phân loại gốc của COCO.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**
  - Ở `round0`, 20 ảnh được chọn trải đều theo đoạn ghi nên gồm nhiều khung hình thoáng, ít vật (trung bình 2.3 box/ảnh, chỉ 4 `truck`).
  - Ở `round1` và `round2`, model ưu tiên ảnh có độ bất định cao: nhiều cảnh đông xe chồng lấn (`round1` trung bình 4.5 box/ảnh), ngược sáng, có rơ-moóc dễ gây nhầm (`d19_060.jpg`), hoặc chứa các mẫu `truck` khó (`round2` chọn được 10 box `truck`). Nhờ tập trung gán nhãn vào vùng model yếu thay vì chọn đều ngẫu nhiên, số box cần chỉnh giảm mạnh từ 18 box (`round1`) xuống chỉ còn 1 box (`round2`), đồng thời `mAP50` vẫn tăng đều qua từng vòng.

## 5. Giới hạn

- **Giới hạn của bộ test 30 ảnh từ 3 đoạn ghi:** Số lượng ảnh nhỏ và chỉ đến từ 3 đoạn ghi khiến các khung hình có độ tương đồng về bối cảnh, điều kiện ánh sáng và góc camera. Đặc biệt số mẫu test của `truck` (13 box) và `pedestrian` (11 box) rất ít — chỉ cần model đúng hoặc sai thêm 1–2 box là `AP50` của lớp đó đã biến động mạnh, dẫn đến `mAP50` dễ bị nhiễu thống kê và chưa phản ánh đầy đủ khả năng tổng quát hóa ở điều kiện thời tiết/ban đêm hay tuyến đường khác.
- **Vòng dừng và kế hoạch nếu có thêm 2 giờ:** Tôi dừng ở `round2` vì đã hoàn thành đủ 2 vòng active learning bắt buộc với `mAP50` tăng đều lên `0.762`. Nếu có thêm 2 giờ, tôi sẽ: (1) chạy tiếp `round3` trên danh sách `selections/round3.txt` đã sinh ra để tiếp tục bổ sung mẫu `truck` và `pedestrian`, (2) rà lại nhất quán nhãn giữa các xe van thân kín và pickup thùng chuyên dụng trong tập train, và (3) tách riêng một tập validation từ pool (không đụng vào bộ test) để thử nghiệm weight lớn hơn (`yolo26s.pt`) hoặc mở khóa thêm layer backbone.
