# CHÚ THÍCH MÔ HÌNH EEG — từ ý tưởng đến kết quả

Đọc file này như một câu chuyện liền mạch: ý tưởng → dữ liệu → input →
mô hình xử lý → output → train → test → kết quả.

---

## Bước 1 — Ý tưởng

Khi một người nhìn một bức ảnh, não phát ra sóng điện yếu, đo được bằng
mũ điện cực trên đầu (điện não đồ EEG). Ý tưởng của đề tài: **chỉ từ sóng
não, đoán người đó đang xem ảnh thuộc lớp nào** — ví dụ đàn piano, con
chó, chiếc ghế… trong 40 lớp ảnh. Lưu ý ngay từ đầu: đây là **đoán có
căn cứ**, không phải đọc suy nghĩ và không khôi phục được bức ảnh.

## Bước 2 — Dữ liệu

Nhóm dùng bộ dữ liệu công khai EEGCVPR40: 6 người đội mũ 128 điện cực,
xem ảnh thuộc 40 lớp của ImageNet, máy ghi lại sóng não trong lúc xem.
Nhóm lấy bản đã tiền xử lý sẵn của dự án Thought2Text (file
`eeg_14_70.npz`): sóng được lọc giữ dải tần 14–70 Hz, cắt cửa sổ
20–460 mili-giây sau khi ảnh hiện. Sau khi loại mẫu nhiễu còn
**11.940 mẫu**, chia thành train 7.959 / val 1.994 / test 1.987,
chia theo ảnh để cùng một ảnh không xuất hiện ở cả train lẫn test.

## Bước 3 — Input là gì

Input của mô hình **không phải ảnh**. Input là một **bảng số**:
220 hàng (mốc thời gian) × 128 cột (kênh điện cực). Mỗi ô là điện áp
sóng não tại một điện cực ở một thời điểm. Trước khi đưa vào, bảng số
được chuẩn hoá (trừ trung bình, chia độ lệch chuẩn tính trên tập train)
để mọi con số về cùng thang đo. Hình sóng vẽ trong các bản demo chỉ là
đồ thị vẽ từ các con số này; mô hình chỉ nhìn thấy số.

## Bước 4 — Mô hình xử lý qua từng lớp ra sao

Mô hình là mạng CNN1D cơ bản, 62.264 tham số (con số tự điều chỉnh khi
học). Bảng số chảy từ trên xuống:

1. **Conv1D 48 khuôn mẫu, rộng 5 mốc**: 48 "khuôn hình dạng sóng" trượt
   dọc trục thời gian; chỗ nào sóng giống khuôn, nó ghi nhận dấu hiệu.
2. **MaxPooling**: thu chiều thời gian còn một nửa (220 → 110 mốc),
   giữ dấu hiệu mạnh nhất, bỏ chi tiết thừa.
3. **Conv1D 96 khuôn mẫu, rộng 3 mốc**: tổ hợp các dấu hiệu đơn giản
   thành dấu hiệu phức tạp hơn.
4. **MaxPooling**: thu tiếp 110 → 55 mốc.
5. **GlobalAveragePooling**: nén toàn bộ thành 96 con số tóm tắt.
6. **Dense 128**: lớp suy luận từ 96 dấu hiệu.
7. **Dropout 0,35** (chỉ khi học): tắt ngẫu nhiên 35% nơ-ron để mô hình
   không dựa vào vài nơ-ron nhớ đáp án — chống học vẹt.
8. **Dense 40 + Softmax**: biến điểm số thành xác suất.

## Bước 5 — Output là gì

Output là **40 xác suất, cộng lại bằng 100%**, mỗi xác suất ứng với một
lớp ảnh. Lớp có xác suất cao nhất được lấy làm đáp án đoán. Ví dụ thật,
mẫu test số 1227: mô hình cho lớp n02992529 xác suất 92,94%, lớp thứ hai
chỉ 6,97% — đáp án thật đúng là n02992529. Nhưng cũng có mẫu mô hình tự
tin 94,75% mà vẫn sai (mẫu 287): output là xác suất đoán, không phải
khẳng định chắc chắn.

## Bước 6 — Train diễn ra thế nào, từng vòng

Ban đầu 62.264 tham số là số ngẫu nhiên, mô hình đoán mò. Mỗi vòng học
(epoch) diễn ra như sau:

1. Lấy từng cụm 32 mẫu train; mỗi mẫu sóng được **dịch ngẫu nhiên tối đa
   10 mốc thời gian** (tăng cường dữ liệu) để mô hình học dấu hiệu thật
   thay vì nhớ vị trí sóng.
2. Mô hình đoán 40 xác suất cho từng mẫu.
3. So với đáp án thật, tính **loss** (mức sai). Thuật toán Adam vặn nhẹ
   các tham số theo hướng làm loss giảm.
4. Hết một vòng, chấm điểm trên tập **val** (dữ liệu mô hình không học)
   để biết nó giỏi thật hay chỉ nhớ bài.
5. Lặp tối đa 40 vòng; nếu val **5 vòng liền không cải thiện** thì dừng
   sớm và giữ lại bản mô hình có val tốt nhất — chốt chặn học vẹt.

Lần chạy thật: mô hình dừng ở vòng 29, bản tốt nhất ở vòng 24 với val
41,57%. Đường cong học (file `bieu_do_hoc_that_eeg.png`) cho thấy val đi
cùng train và không tụt xa — dấu hiệu học thật.

## Bước 7 — Test diễn ra thế nào

Tập test gồm 1.987 mẫu mô hình **chưa từng thấy** trong lúc học, sóng
giữ nguyên không dịch, Dropout tắt. Mỗi mẫu: đưa bảng số vào, lấy lớp
xác suất cao nhất, so với đáp án thật, đếm đúng/sai. Kết quả:
**787/1.987 mẫu đúng = 39,61%**. Lệnh `python eeg_co_ban.py check <số mẫu>`
cho xem từng mẫu cụ thể: 5 lớp đoán cao nhất, đáp án thật, ĐÚNG/SAI.

## Bước 8 — Kết quả và ý nghĩa

- Đoán mò trong 40 lớp đúng 2,5%. Mô hình đúng 39,61% trên test —
  **gấp khoảng 16 lần đoán mò**: sóng EEG thật sự chứa thông tin về lớp
  ảnh đang xem.
- **Học thật, không học vẹt**: bản cơ bản ban đầu chênh train–val ~6 điểm
  (48,89% so với 42,93%). Bản chống học vẹt đầu tiên chênh chỉ ~0,5 điểm
  nhưng test tụt còn 33,37%. Bản tinh chỉnh cuối (khuôn 48/96, Dense 128,
  Dropout 0,35, dịch sóng ±10 mốc) đạt train 46,31%, val 41,57%,
  test 39,61% — chênh ~4,7 điểm, cân bằng giữa học thật và điểm số.
  Kết quả dao động vài điểm theo lần chạy nên code cố định hạt giống 42.
- **Giới hạn**: sóng EEG rất nhiễu, mỗi người sóng một khác, chỉ 6 người
  tham gia nên dữ liệu ít; mô hình chỉ đoán lớp ảnh trong 40 lớp cố
  định, không khôi phục được ảnh, và còn xa mức ứng dụng thực tế.
  Bản đầy đủ của nhóm với nhiều tinh chỉnh hơn đạt 47,41%.

Một câu chốt để nói trước thầy: "Mô hình phân loại xác suất lớp ảnh từ
bảng số sóng não 220×128; kết quả trên dữ liệu chưa từng thấy cao hơn
đoán mò khoảng 16 lần và không học vẹt, nhưng còn xa mức ứng dụng."
