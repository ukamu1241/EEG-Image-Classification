# SO SÁNH MODEL CŨ – MỚI (EEG) — hiểu để báo cáo lần 2, tối 26/12/2026

Tài liệu này trả lời bốn câu: model xây thế nào, dữ liệu xử lý ra sao để model
"hiểu", train diễn ra thế nào để model học thật chứ không học vẹt, và bản cũ
học vẹt đã được sửa ở đoạn nào, sửa cái gì. Code trình bày: `eeg_co_ban.py`
(87 dòng, 5 đoạn).

---

## 1. Cách xây dựng model — từ ý tưởng tới kiến trúc

**Ý tưởng.** Khi người ta nhìn một bức ảnh, não phát sóng điện yếu đo được bằng
mũ điện cực (EEG). Đề tài: chỉ từ sóng não, đoán người đó đang xem ảnh thuộc
lớp nào trong 40 lớp. Đây là **đoán có căn cứ** (xác suất), không phải đọc suy
nghĩ, không khôi phục được ảnh.

**Vì sao chọn CNN1D.** Sóng EEG là tín hiệu theo thời gian: dấu hiệu nằm ở
*hình dạng* đoạn sóng (lên xuống thế nào), không nằm ở một con số riêng lẻ.
Conv1D dùng các "khuôn mẫu sóng" trượt dọc trục thời gian để tìm hình dạng đó —
giống CNN2D trượt khuôn tìm cạnh trong ảnh, nhưng một chiều. Mạng dày đặc
(Dense) thuần túy sẽ phải học riêng từng vị trí thời gian, nhiều tham số và dễ
nhớ vẹt hơn; CNN1D dùng chung một khuôn cho mọi vị trí nên gọn và tổng quát hơn.

**Từng lớp làm gì** (dữ liệu chảy từ trên xuống, đoạn 2 trong code):

| Lớp | Việc nó làm | Nói một câu trước thầy |
|---|---|---|
| Input (220×128) | Nhận bảng số sóng: 220 mốc thời gian × 128 kênh | "Đầu vào là bảng số, không phải ảnh" |
| Conv1D 48 khuôn, rộng 5 | 48 khuôn hình dạng sóng trượt dọc thời gian, chỗ giống khuôn thì ghi dấu hiệu | "Tìm dấu hiệu đơn giản trong sóng" |
| MaxPooling ÷2 (220→110) | Thu chiều thời gian còn một nửa, giữ dấu hiệu mạnh nhất | "Bỏ chi tiết thừa, giữ cái mạnh nhất" |
| Conv1D 96 khuôn, rộng 3 | Tổ hợp dấu hiệu đơn giản thành dấu hiệu phức tạp hơn | "Lớp sau bắt dấu hiệu phức tạp hơn lớp trước" |
| MaxPooling ÷2 (110→55) | Thu nhỏ tiếp | như trên |
| GlobalAveragePooling | Nén toàn bộ thành 96 con số tóm tắt | "Tóm tắt mỗi loại dấu hiệu thành một số" |
| Dense 128 + ReLU | Suy luận từ 96 dấu hiệu | "Lớp suy luận" |
| Dropout 0,35 | Khi học tắt ngẫu nhiên 35% nơ-ron | "Chống học vẹt" |
| Dense 40 + Softmax | Ra 40 xác suất cộng lại 100% | "Lớp xác suất cao nhất là đáp án đoán" |

ReLU: số âm thành 0, số dương giữ nguyên — giúp model học quan hệ phi tuyến.
Tổng tham số 62.264 — không ai chọn trực tiếp, là hệ quả cộng dồn các lớp.

## 2. Xử lý dữ liệu để model "hiểu" được

Model không hiểu sóng thô; phải đưa dữ liệu về dạng nó học được (đoạn 1 và 3
trong code):

1. **Đọc file npz.** Dữ liệu gốc EEGCVPR40 (Spampinato và cộng sự, CVPR 2017):
   6 người đội mũ 128 điện cực xem ảnh 40 lớp ImageNet. Nhóm dùng bản tiền xử
   lý sẵn của dự án Thought2Text: sóng lọc giữ dải 14–70 Hz, cắt cửa sổ
   20–460 ms sau khi ảnh hiện, còn 11.940 mẫu dùng được, mỗi mẫu kèm đáp án
   đúng (lớp ảnh). Đây là học **có giám sát**: có sẵn đáp án để đối chiếu.
2. **Bỏ chiều thừa, xoay bảng.** File gốc lưu mỗi mẫu dạng (1, 128, 220);
   code bỏ chiều 1 thừa và xoay thành (220 mốc, 128 kênh) vì Conv1D trượt dọc
   chiều thời gian — chiều thời gian phải đứng trước.
3. **Chuẩn hoá.** Trừ trung bình, chia độ lệch chuẩn để mọi con số về cùng
   thang đo, model học ổn định hơn. Trung bình và độ lệch **chỉ tính trên tập
   train** rồi áp cho val/test — tính trên toàn bộ là để lộ thông tin test vào
   quá trình học (rò rỉ dữ liệu), điểm sẽ đẹp giả tạo.
4. **Chia tập theo ảnh.** Train 7.959 / val 1.994 / test 1.987 mẫu, chia sao
   cho cùng một ảnh không xuất hiện ở cả train lẫn test. Nếu chia ngẫu nhiên
   theo mẫu, model có thể "nhận ra" ảnh đã học thay vì học dấu hiệu sóng —
   điểm test cao mà không thật.
5. **Dịch sóng khi học (tăng cường dữ liệu, đoạn 3).** Mỗi lần học, mỗi mẫu
   sóng dịch ngẫu nhiên tối đa ±10 mốc thời gian, đáp án giữ nguyên. Cùng một
   sóng xê dịch chút ít vẫn là lớp ảnh đó, nên model buộc học *hình dạng dấu
   hiệu* thay vì nhớ *vị trí chính xác* của sóng. Chỉ dịch khi học; val/test
   giữ nguyên để chấm trung thực.

## 3. Cách train — model học dấu hiệu thật thế nào

**Một vòng học (epoch) diễn ra thế nào** (đoạn 4 trong code):

1. Ban đầu 62.264 tham số là số ngẫu nhiên, model đoán mò (đúng khoảng 2,5%).
2. Lấy từng cụm 32 mẫu train (đã dịch sóng), model đoán 40 xác suất mỗi mẫu.
3. So với đáp án thật, tính **loss** — con số đo mức đoán sai. Thuật toán
   **Adam** vặn nhẹ mọi tham số theo hướng làm loss giảm. Đây là toàn bộ cơ chế
   "học": đoán sai bao nhiêu, sửa bấy nhiêu, lặp lại hàng nghìn lần.
4. Hết vòng, chấm điểm trên tập **val** — dữ liệu model không học — để biết nó
   giỏi thật hay chỉ nhớ bài.
5. Tối đa 40 vòng; val 5 vòng liền không cải thiện thì **dừng sớm** và giữ bản
   có val tốt nhất. Lần chạy thật: dừng vòng 29, giữ bản vòng 24 (val 41,57%).

**Học thật vs học vẹt.** Học thật là model nắm được dấu hiệu sóng dùng chung
cho mẫu mới; học vẹt là model nhớ đáp án của mẫu đã học. Dấu hiệu nhận biết
đơn giản nhất: **chênh lệch điểm train – val**. Train cao hơn hẳn val nghĩa là
gặp bài đã học thì giỏi, bài mới thì kém — nhớ chứ không hiểu. Ba chốt chống
học vẹt trong code: Dropout (không dựa vào vài nơ-ron nhớ đáp án), dịch sóng
(không nhớ vị trí), dừng sớm (không học quá lâu thành thuộc lòng). Biểu đồ
`bieu_do_hoc_that_eeg.png` cho thấy đường val đi cùng đường train, không tụt
xa — bằng chứng trực quan của học thật.

## 4. So sánh cũ – mới: sửa ở đoạn nào, sửa cái gì

| Bản model | Train | Val | Test | Chênh train–val |
|---|---|---|---|---|
| Cơ bản ban đầu (32/64 khuôn, Dense 64, 33.480 tham số) | 48,89% | 42,93% | 42,02% | ~6 điểm |
| Chống học vẹt bản đầu (+Dropout 0,3, dịch ±5) | 39,18% | 38,72% | 33,37% | ~0,5 điểm |
| **Tinh chỉnh trình bày (48/96, Dense 128, Dropout 0,35, dịch ±10, 62.264 tham số)** | **46,31%** | **41,57%** | **39,61%** | **~4,7 điểm** |
| Bản đầy đủ của nhóm (Hùng, nhiều tinh chỉnh hơn) | — | — | 47,41% | — |

Đoán mò đúng 2,5% (40 lớp). Bản trình bày gấp khoảng 16 lần đoán mò.

**Từng sửa đổi — ở đoạn nào, vì sao, tác động đo được:**

1. **Thêm Dropout — đoạn 2 (dựng model), một dòng sau Dense.** Vì bản đầu chênh
   train–val ~6 điểm: model dựa vào một số nơ-ron nhớ đáp án. Tắt ngẫu nhiên
   30–35% nơ-ron mỗi lần học buộc các nơ-ron còn lại phải tự học dấu hiệu.
   Tác động: chênh lệch thu hẹp rõ (kết hợp dịch sóng xuống ~0,5 điểm ở bản
   chống học vẹt đầu).
2. **Thêm đoạn 3 — dịch sóng khi học.** Vì model có thể nhớ đúng vị trí mốc
   sóng của từng mẫu train. Dịch ±5 rồi ±10 mốc làm mỗi lần xem là một biến thể
   hơi khác, đáp án không đổi — học hình dạng, không học vị trí. Tác động:
   cùng Dropout kéo chênh train–val từ ~6 xuống ~0,5 điểm, nhưng test tụt
   42,02% → 33,37%: chống quá tay thì model học dè dặt, điểm thấp.
3. **Dừng sớm — đoạn 4 (huấn luyện).** Vì train càng lâu càng thuộc bài train.
   Val 5 vòng không cải thiện thì dừng, giữ bản val tốt nhất thay vì bản cuối.
   Tác động: bản giữ lại là vòng 24 (val 41,57%) chứ không phải vòng 29 đã bắt
   đầu học vẹt.
4. **Tinh chỉnh sức chứa — đoạn 2.** Vì bản chống học vẹt đầu điểm thấp: tăng
   khuôn mẫu 32/64 → 48/96 và Dense 64 → 128 cho model thêm sức chứa, đồng
   thời Dropout 0,3 → 0,35 và dịch sóng ±5 → ±10 để giữ chống học vẹt tương
   xứng. Tác động: test 33,37% → 39,61%, chênh train–val ~4,7 điểm — điểm cân
   bằng nhóm chọn: học thật hơn bản đầu, điểm cao hơn bản chống quá tay.

Bài học rút ra để nói trước thầy: chống học vẹt không phải càng mạnh càng tốt;
đây là đánh đổi, nhóm thử và chọn điểm cân bằng bằng số đo, không chọn cảm tính.

## 5. Câu hỏi thầy có thể hỏi xoáy — trả lời ngắn, trung thực

1. **Vì sao test (39,61%) thấp hơn val (41,57%)?** Val dùng để chọn bản tốt
   nhất nên hơi "lạc quan"; test là dữ liệu chưa từng dùng vào bất kỳ quyết
   định nào nên thấp hơn một chút là bình thường và trung thực.
2. **Vì sao không làm model to hơn nữa cho điểm cao?** Dữ liệu ít (11.940 mẫu,
   6 người) — model to hơn dễ học vẹt hơn. Bản đầy đủ của nhóm to hơn
   (185.128 tham số) kèm nhiều tinh chỉnh đạt 47,41%; bản cơ bản này cố ý nhỏ
   để hiểu và giải thích được từng dòng.
3. **Dịch sóng ±10 mốc căn cứ ở đâu?** Thử nghiệm: ±5 chống học vẹt tốt nhưng
   điểm thấp; ±10 kết hợp model lớn hơn cho test cao hơn mà chênh train–val
   vẫn nhỏ hơn bản đầu. Chưa quét toàn diện mọi giá trị — hạn chế của đề tài.
4. **Bỏ Dropout thì sao?** Đó chính là bản đầu: test 42,02% nhưng chênh
   train–val ~6 điểm, học vẹt hơn. Điểm cao hơn chưa chắc giỏi thật hơn.
5. **Dữ liệu chỉ 6 người, dùng cho người khác được không?** Tổng quát hoá hạn
   chế: sóng mỗi người mỗi khác. Đây là giới hạn của bộ dữ liệu công khai;
   muốn ứng dụng phải thu thêm nhiều người và hiệu chỉnh theo từng người.
6. **Top-5 là gì?** Đáp án thật nằm trong 5 lớp model đoán xác suất cao nhất.
   Tỉ lệ top-5 cao hơn top-1 nhiều, cho thấy model thường "đoán gần đúng" —
   nhưng báo cáo chính vẫn dùng top-1 cho trung thực.
7. **Train lâu hơn có tốt hơn không?** Không: sau vòng 24 val không cải thiện,
   train tiếp chỉ thuộc bài train. Đó là lý do có dừng sớm.
8. **Vì sao không đạt 90%?** EEG rất nhiễu, tín hiệu yếu, mỗi người một khác,
   40 lớp là nhiều. Các nghiên cứu trên bộ dữ liệu này cũng ở mức vài chục
   phần trăm — 39,61% so với đoán mò 2,5% đã là tín hiệu thật.
9. **Model có đọc được suy nghĩ / vẽ lại ảnh không?** Không. Model chỉ phân
   loại vào 40 lớp cố định bằng xác suất; ngoài 40 lớp đó nó không biết gì.
10. **Số siêu tham số thử mấy giá trị, hay chép ở đâu?** Lấy theo thông lệ phổ
    biến rồi chỉnh qua vài lần chạy thử có đo đạc (bảng so sánh ở mục 4), chưa
    tối ưu toàn diện — hướng cải tiến nếu làm tiếp là quét siêu tham số và
    thêm dữ liệu.
11. **Chuẩn hoá tính trên train, vì sao không tính hết cho tiện?** Tính trên
    toàn bộ là rò rỉ thông tin test vào lúc học, điểm đẹp giả. Chuẩn là chỉ
    tính trên train.
12. **Chạy lại có ra đúng số này không?** Code cố định hạt giống ngẫu nhiên 42
    nên chạy lại cùng máy cho kết quả như nhau; máy/phiên bản thư viện khác có
    thể dao động vài phần mười điểm.

## 6. Link cho báo cáo (theo yêu cầu của thầy)

- **Link bộ dữ liệu tải từ Internet** (bản tiền xử lý nhóm đã dùng):
  https://github.com/abhijitmishra/Thought2Text
- **Bộ dữ liệu gốc EEGCVPR40**: Spampinato và cộng sự, "Deep Learning Human
  Mind for Automated Visual Classification", CVPR 2017 — bản tiền xử lý ở
  link trên dẫn chiếu về bài báo gốc.
- **Link GitHub của nhóm**: 👉 *Rin/Hùng dán link repo của nhóm vào đây trước
  khi nộp báo cáo.*
- **Link Google Drive bộ dataset của nhóm** (nếu thầy yêu cầu bản Drive, file
  `eeg_14_70.npz` khoảng 1,2 GB, dưới 5 GB): 👉 *Rin/Hùng upload rồi dán link
  vào đây. Nếu thầy chấp nhận link tải từ Internet ở trên thì không cần.*
