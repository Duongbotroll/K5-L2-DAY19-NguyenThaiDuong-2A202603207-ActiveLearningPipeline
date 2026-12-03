# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (YOLO26n pre-train trên COCO). Mọi vòng dùng cùng weight và cùng cấu hình train của notebook (50 epoch, `imgsz=640`, `freeze=23`).
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): 30 ảnh từ 3 đoạn ghi R04, R05, R06 (mỗi đoạn 10 ảnh). Tổng 102 box: `car` 82, `truck` 9, `pedestrian` 11. Có 2 ảnh không có vật đạt tiêu chí (d19_139, d19_267).
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** dùng `al.py init --seed 42` và giữ nguyên danh sách gợi ý. Danh sách phủ đủ 7 đoạn ghi trong pool (R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh, R10 2 ảnh), các ảnh cùng đoạn cách nhau ít nhất 3 giây. Tôi giữ danh sách này vì mục tiêu của vòng 0 là cho model thấy nhiều bối cảnh khác nhau (ngược sáng, bóng râm, đường phố đông xe đỗ, nút giao, đường vắng) thay vì nhiều ảnh gần giống nhau trong một đoạn. Danh sách có 3 ảnh không có vật (d19_039, d19_155, d19_278), giúp model học cả trường hợp không có vật nào.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có):
  - Nhà xe RV/motorhome → `truck` (d19_272). Guideline không nhắc tới; tôi xếp vào `truck` vì là xe lớn thân kín, không phải xe buýt.
  - Tàu điện nhẹ (light rail) → bỏ (d19_156). Xử lý giống xe buýt: không thuộc 3 lớp.
  - Van thân kín, không kính hông, sơn logo công ty → `truck` (test d19_024, vòng 1 d19_008). Van chỉ thấy phần trên, không rõ loại → `car` (d19_084).
  - Rơ-moóc chở đồ có vách lưới nhìn từ phía sau, không thấy xe kéo → không gán gì (d19_007, d19_047, d19_030, d19_119, d19_191, d19_229, d19_230). Đây là trường hợp "rơ-moóc che xe kéo" của guideline, tôi áp dụng thống nhất cho mọi ảnh cùng cảnh.
  - Pickup thùng thấp (kể cả có giá chở thang) → `car` (d19_037, d19_220); pickup lắp thùng dịch vụ hai bên → `truck` (d19_070, d19_119).
  - Xe bị cột hoặc bụi cây che ngang thân, đèn hậu và phần đầu tách rời → một box bao cả hai phần (d19_170, d19_280).

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.706 | 0.796 | 0.765 | 0.780 | 0.843 | 0.408 | 0.866 |
| round0 | 20 | 0.722 | 0.891 | 0.804 | 0.845 | 0.920 | 0.440 | 0.806 |
| round1 | 35 | 0.814 | 0.884 | 0.824 | 0.853 | 0.921 | 0.696 | 0.826 |
| round2 | 50 | 0.785 | 0.876 | 0.833 | 0.854 | 0.923 | 0.591 | 0.843 |

Số TP / FP / FN theo lớp (từ `metrics.json`):

| Model | car | truck | pedestrian |
|---|---|---|---|
| baseline | 65 / 10 / 17 | 6 / 9 / 3 | 7 / 1 / 4 |
| round0 | 73 / 7 / 9 | 4 / 2 / 5 | 5 / 1 / 6 |
| round1 | 74 / 9 / 8 | 4 / 0 / 5 | 6 / 2 / 5 |
| round2 | 74 / 9 / 8 | 3 / 1 / 6 | 8 / 2 / 3 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 54 / 4 / 1 / 11 / 5 | d19_238 (điểm 0,949): có người đứng sát cột đèn, xe tải sàn bị SUV che gần hết và nhiều xe trắng chồng nhau ở xa. d19_288 (0,910): ngược sáng mạnh, lóa kính lái, dãy xe đỗ dày ở hai bên. d19_230 (0,883): có rơ-moóc lưới giữa đường mà vòng 0 đã dạy là "không gán", trong khi COCO coi là xe. |
| round2 | 15 / 15 | 38 / 1 / 1 / 8 / 5 | d19_012 (0,853): dãy xe đỗ sát nhau trong bóng râm, khó tách từng xe. d19_172 (0,798): nhiều xe nhỏ ở xa gần ngưỡng 16 px và một người đứng cạnh cột. d19_119 (0,727): pickup gắn thùng dịch vụ, rơ-moóc lưới và xe tải thùng cùng xuất hiện, dễ nhầm `car`/`truck`. |

Model chọn đủ 15 ảnh ở cả hai vòng và tôi đã duyệt hết. Tỉ lệ "thêm" cao (11 box ở vòng 1, 8 box ở vòng 2) cho thấy lỗi chính của pre-label là bỏ sót xe nhỏ hoặc bị che, không phải box sai vị trí.

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** mAP50 tăng từ 0,706 (baseline) lên 0,785 (round2), cao nhất 0,814 ở round1. `car` tăng từ 0,843 lên 0,923 và số xe bỏ sót giảm từ 17 xuống 8. `truck` tăng từ 0,408 lên 0,591. `pedestrian` gần như giữ nguyên (0,866 → 0,843). Lý do lớn nhất là khác biệt định nghĩa lớp: COCO coi pickup là `truck`, còn guideline xếp pickup thùng thấp vào `car`. Baseline đoán `truck` với độ tin cậy cao trên các pickup như d19_037 (0,89), d19_184 (0,77), d19_220 (0,68), d19_084 (0,67), nên vừa bỏ sót `car` vừa nhận nhầm `truck`. Sau khi train trên nhãn của tôi, các lỗi này biến mất.
- **Lớp cải thiện nhiều nhất và lớp kém nhất:** `car` cải thiện ổn định nhất vì có nhiều mẫu nhất (138 box `car` trong 50 ảnh train, so với 11 box `truck` và 13 box `pedestrian`). `truck` là lớp kém nhất và dao động mạnh: 0,440 → 0,696 → 0,591. Tập train chỉ có 11 box `truck`, lại gồm nhiều kiểu rất khác nhau (xe tải thùng, xe gắn thùng dịch vụ, van chở hàng, RV), nên model chưa học được ranh giới `car`/`truck`. Ở d19_272, cả 3 box `truck` (xe tải thùng, xe gắn thùng dịch vụ, RV) bị bỏ sót ở mọi vòng; ở d19_024, van chở hàng bị đoán là `car` (0,51). Riêng `pedestrian` giảm ở round0 (FN 4 → 6) vì 20 ảnh vòng 0 chỉ có 5 người, rồi hồi lại ở round2 (FN 3) khi các vòng sau bổ sung thêm người đi bộ.
- **Lỗi theo ID ảnh:**
  - *Bỏ sót:* d19_042, người đứng cạnh gốc cây tại (368,132)–(381,165), bị bỏ sót ở **mọi** phase kể cả baseline. Giả thuyết: người mặc đồ tối, đứng trong bóng cây, ngược sáng, box hẹp 13 px và một phần thân bị thân cây che, nên đặc trưng gần giống thân cây. Tập train có rất ít người đứng trong bóng tối kiểu này.
  - *Nhận nhầm:* d19_253, round2 dự đoán `pedestrian` (0,55) tại (440,122)–(466,181). Đây là người **đang đạp xe**, guideline yêu cầu bỏ. Giả thuyết: weight COCO đã học "person" bao gồm cả người trên xe đạp, và tập train của tôi gần như không có ví dụ người đạp xe để dạy model bỏ trường hợp này.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0:** vòng 0 trải đều 7 đoạn ghi, trung bình khoảng 2,2 box/ảnh và có 3 ảnh rỗng. Ảnh model chọn đông vật hơn nhiều: 4,7 box/ảnh ở vòng 1 và 3,2 box/ảnh ở vòng 2, không có ảnh rỗng. Chúng tập trung vào R07 và R08 (5 ảnh mỗi đoạn ở một vòng), là các đoạn có xe đỗ dày, rơ-moóc lưới và xe tải, đúng những chỗ model còn yếu. Nhờ vậy mỗi ảnh gán ở vòng 1 và 2 mang nhiều thông tin hơn: chỉ 15 ảnh vòng 1 đã làm mAP50 tăng từ 0,722 lên 0,814. Mặt trái là ảnh bị lặp cảnh: cùng một cảnh rơ-moóc xuất hiện ở d19_030, d19_119, d19_229, nên vòng 2 thêm 15 ảnh nhưng mAP50 lại giảm.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?** Test chỉ có 9 box `truck` và 11 box `pedestrian`, nên một box đúng hay sai đã đổi AP50 của lớp đó khoảng 0,1. Mức giảm mAP50 từ 0,814 (round1) xuống 0,785 (round2) chủ yếu đến từ việc `truck` mất 1 TP (4 → 3), nên tôi không coi đây là bằng chứng model kém đi. Ba đoạn ghi test (R04–R06) không có trong pool, nên kết quả đo khả năng tổng quát sang cảnh mới, nhưng chỉ với 3 cảnh. Ngoài ra, khi soát FP sau vòng 2, tôi phát hiện bộ test có sót nhãn: dự đoán `car` ở d19_170 (40,148)–(74,173), conf 0,76, và ở d19_184 (106,161)–(131,179), conf 0,67, thực ra là xe thật bị che một phần mà tôi đã bỏ sót khi gán test. Theo quy tắc, tôi giữ nguyên bộ test đã chốt, nên precision và AP50 `car` đang bị đo thấp hơn thực tế một chút. Cuối cùng, mỗi vòng chỉ train một lần với một seed, nên chưa tách được dao động ngẫu nhiên khỏi tác động của dữ liệu.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?** Tôi dừng ở round2 vì đã hoàn thành đủ hai vòng active learning theo rubric. Model đã chọn sẵn 15 ảnh cho vòng 3 (`selections/round3.txt`). Nếu có thêm hai giờ, tôi sẽ: (1) làm vòng 3; (2) chủ động bổ sung ảnh có `truck`, van chở hàng và người đạp xe từ pool, vì đây là các lỗi lặp lại; (3) loại bớt ảnh trùng cảnh trong danh sách model chọn để tránh lãng phí công gán; (4) train mỗi vòng với 2–3 seed để biết mức dao động của mAP50.
