# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (COCO), dùng chung cho mọi vòng. Cấu hình mặc định của notebook: 50 epoch, ảnh 640, `freeze=23`.
- **Số ảnh test và số box theo từng lớp:** 30 ảnh (R04, R05, R06), 102 box: `car` 78, `truck` 12, `pedestrian` 12. Bốn ảnh có 0 box vì mọi xe đều thấp hơn 16 px: d19_035, d19_068, d19_139, d19_267.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Tôi bắt đầu từ gợi ý `init --seed 42`. Danh sách này có 4 ảnh không có vật nào đạt 16 px (d19_039, d19_155, d19_195, d19_278) và khoảng 6 ảnh chỉ có một box, nên rất phí ngân sách 20 ảnh. Tôi giữ cách chia theo đoạn ghi: R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh, R10 lấy 2 ảnh. Trong mỗi đoạn, tôi chọn ảnh có nhiều vật cao từ 16 px trở lên, ưu tiên ảnh có `truck` và `pedestrian` vì đây là hai lớp hiếm. Tôi đếm vật bằng một detector COCO chạy trước trên pool, không xem bộ test. Hai ảnh cùng đoạn cách nhau ít nhất 8 giây, chặt hơn mức 3 giây bài yêu cầu. Kết quả là 92 box (`car` 67, `truck` 11, `pedestrian` 14), trung bình 4,6 box mỗi ảnh. Hạn chế: d19_113 và d19_276 (R07) chụp cùng một xe tải khung lồng, chỉ cách nhau 9 giây.
- **Quy ước tôi tự thêm khi gán nhãn:**
  - Nhà di động (RV/motorhome) gán `truck`: d19_272 (hai xe ở giữa và bên phải), d19_088.
  - Van chở hàng thân kín có giá nóc gán `truck`: d19_024, d19_017. Xe chở hàng có khung lồng cao hơn cabin gán `truck`: d19_113, d19_230, d19_191.
  - Pickup thùng thấp nhìn từ sau hoặc từ bên hông gán `car`: d19_037, d19_084, d19_184, d19_212, d19_220, d19_124, d19_129, d19_219, d19_276.
  - Xe tải gắn bảng mũi tên báo công trình gán `truck`: d19_137.
  - Biển quảng cáo hoặc bảng chữ có hình xe không gán: d19_149, d19_142.
  - Mảnh xe ở mép ảnh mà không nhận ra lớp thì bỏ: d19_007, d19_012, d19_102.
  - Người đang đạp xe đạp không gán: d19_253.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.684 | 0.806 | 0.775 | 0.790 | 0.890 | 0.358 | 0.804 |
| round0 | 20 | 0.772 | 0.819 | 0.843 | 0.831 | 0.928 | 0.632 | 0.757 |
| round1 | 35 | 0.784 | 0.830 | 0.863 | 0.846 | 0.947 | 0.684 | 0.719 |
| round2 | 50 | 0.736 | 0.813 | 0.853 | 0.833 | 0.915 | 0.648 | 0.646 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 56 / 2 / 1 / 9 / 10 | **d19_043** (điểm 0,927): xe tải thùng trắng có hai box chồng nhau, một `car` một `truck`. Model chưa phân biệt được van và xe tải thùng. **d19_093**: model gọi xe buýt nối toa là `truck`, vì ảnh vòng 0 không có xe buýt nào làm mẫu âm. **d19_177, d19_064**: xe đỗ sát nhau bị gộp vào một box. |
| round2 | 15 / 15 | 30 / 0 / 0 / 3 / 7 | **d19_063** (điểm 0,703): xe tải thùng ở xa và một mảnh xe ở mép ảnh. **d19_142**: model gọi một tấm biển chữ trắng là `truck`. **d19_122, d19_140**: hai box `car`/`truck` trùng trên cùng một xe. **d19_036, d19_039**: model không đoán ra box nào nên ảnh nhận điểm mặc định 0,5. Hai ảnh này thật sự trống (ngược sáng, đường không có xe) và được duyệt với 0 box. |

Vòng 3 không thực hiện. Vòng 2 đã sinh `selections/round3.txt` gồm 15 ảnh và `prelabels/round3.xml`.

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** model cuối (round2) có mAP50 0,736, cao hơn baseline 0,684. Mức cao nhất là round1 với 0,784. Lớp `truck` tăng mạnh nhất, từ 0,358 lên 0,648 (đỉnh 0,684 ở round1). Lớp `car` tăng nhẹ, từ 0,890 lên 0,915. Lớp `pedestrian` lại giảm, từ 0,804 xuống 0,646.
- **Lớp cải thiện nhiều nhất và lớp kém nhất:**
  - `truck` cải thiện nhiều nhất vì định nghĩa trong hướng dẫn gán nhãn khác COCO. COCO coi pickup là truck, còn hướng dẫn tính pickup thùng thấp là `car`. Baseline có 9 FP `truck`, phần lớn là pickup. Sau khi fine-tune, model học được quy ước này.
  - `pedestrian` kém nhất. Toàn bộ tập train chỉ có 20 box người đi bộ (14 + 3 + 3), trong khi `freeze=23` khóa backbone. Bộ test cũng chỉ có 12 người, nên mỗi người bị sót làm recall giảm khoảng 8 điểm phần trăm. Từ round1 sang round2, AP50 `pedestrian` giảm 0,07 dù TP tăng từ 7 lên 8. Mức giảm đến từ việc thứ hạng độ tin cậy thay đổi và FP tăng từ 4 lên 5. Vì cỡ mẫu nhỏ, mức chênh này có thể chỉ là dao động ngẫu nhiên.
  - mAP giảm từ 0,784 (round1) xuống 0,736 (round2). Giả thuyết: 15 ảnh vòng 2 chỉ thêm 33 box, gồm 2 ảnh trống và một ảnh trùng cảnh xe tải R07 (d19_047). Lượng thông tin mới ít, trong khi kết quả train lại từ đầu mỗi vòng vẫn dao động. Tôi chỉ train một lần mỗi vòng nên không tách được hai nguyên nhân này.
- **Lỗi theo ID ảnh** (`results/round2/test_predictions.csv`):
  - *Bỏ sót:* **d19_272**, cả 3 box `truck` (hai nhà di động và một xe trắng ở mép trái) đều bị sót. Có lúc model gọi xe ở giữa là `car` (độ tin cậy 0,36). Giả thuyết: quy ước RV là `truck` không xuất hiện trong ảnh train. RV trông giống thùng hàng nhưng ít gặp, nên model không học được.
  - *Bỏ sót thứ hai:* **d19_266**, người cúi vào cốp xe ([278, 144, 298, 189]) bị sót. Giả thuyết: người bị xe và cửa cốp che một phần, tư thế cúi khác dáng đứng hoặc đi trong tập train.
  - *Nhận nhầm:* **d19_267**, model báo `truck` với độ tin cậy 0,64 ở [385, 152, 453, 213]. Chỗ đó là dãy thùng rác lớn màu tối trên vỉa hè. Giả thuyết: khối hộp tối có nắp giống đuôi xe tải thùng nhìn từ xa, và tập train không có thùng rác làm mẫu âm.
  - *Nhầm lớp:* **d19_024**, van chở hàng thân kín (nhãn `truck`) bị đoán là `car` với độ tin cậy 0,69. Ranh giới van và xe tải thùng vẫn là lỗi chính của lớp `truck`.
  - *Lỗi ở nhãn test:* **d19_220**, model báo `car` với độ tin cậy 0,90 ở [68, 158, 109, 181]. Đây thật sự là một xe con mà tôi bỏ sót khi gán nhãn test. Theo quy tắc, tôi không sửa test sau khi đã thấy kết quả. Vì vậy dự đoán đúng này bị tính là FP, và precision/AP của `car` ở mọi phase đều bị đánh giá thấp như nhau.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0:**
  - Ảnh tôi chọn ở vòng 0 thiên về số lượng vật: trung bình 4,6 box mỗi ảnh, nhiều `pedestrian`.
  - Ảnh model chọn thiên về các ca khó ranh giới: van hay xe tải thùng, xe buýt, xe đỗ chồng nhau, mảnh xe ở mép ảnh.
  - Vòng 1 vẫn nhiều box (4,5 box mỗi ảnh). Vòng 2 chỉ còn 2,2 box mỗi ảnh, có 2 ảnh trống, và lặp lại cảnh xe tải R07 đã có ở vòng 0 (d19_007, d19_102, d19_047 so với d19_113, d19_276). Tiêu chí bất định không phạt các ảnh gần giống ảnh đã chọn ở vòng trước khi chúng cách nhau hơn 3 giây.
  - Pre-label giúp vòng 2 nhanh: 30/37 box giữ nguyên. Nhưng tôi vẫn phải rà toàn ảnh, vì có 3 vật bị sót, trong đó có một người đi bộ trong bóng râm ở d19_223.

## 5. Giới hạn

- **Bộ test nhỏ giới hạn cách diễn giải.** Bộ test chỉ có 30 ảnh từ ba đoạn ghi R04–R06, mỗi lớp `truck` và `pedestrian` chỉ có 12 box. Chênh lệch giữa các vòng (0,736–0,784) nhỏ hơn mức dao động khi chỉ một hai box đổi kết quả, nên tôi không kết luận được vòng nào thật sự tốt hơn. Bộ test lại cùng điều kiện ánh sáng và khu vực với vài đoạn ghi trong pool, nên chưa đo được khả năng tổng quát. Ngoài ra nhãn test có ít nhất một lỗi bỏ sót (d19_220), được giữ nguyên vì test đã chốt.
- **Điểm dừng và việc làm thêm.** Tôi dừng ở vòng 2, đúng phạm vi rubric. Model đã chọn 15 ảnh cho vòng 3, nhưng xu hướng mAP vòng 2 không cải thiện. Nếu có thêm hai giờ, tôi sẽ:
  1. Train lại mỗi vòng 3 lần với seed khác nhau để đo độ dao động.
  2. Chạy vòng 3.
  3. So sánh với cách chọn ngẫu nhiên 15 ảnh cùng ngân sách để biết active learning có thật sự hơn không.
  4. Bổ sung tiêu chí đa dạng (phạt ảnh trùng cảnh, giới hạn ảnh trống) và ưu tiên ảnh có `pedestrian`.
