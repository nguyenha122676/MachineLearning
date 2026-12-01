window.ML_QUIZ_BANK = window.ML_QUIZ_BANK || [];
// Tuần 7 (ID 151..175) và Tuần 8 (ID 176..200)
window.ML_QUIZ_BANK.push(
  {
    "id": 151,
    "week": 7,
    "topic": "Quy ước nhãn Perceptron",
    "level": "nhan_biet",
    "question": "Thuật toán Perceptron Learning Algorithm (PLA) sử dụng cặp nhãn chuẩn nào cho bài toán phân loại nhị phân?",
    "options": [
      "{0, 1}",
      "{-1, +1}",
      "{1, 2}",
      "{-1, 0}"
    ],
    "answer": 1,
    "explanation": "PLA dùng hai nhãn đối xứng {-1, +1} để điều kiện phân loại đúng được viết gọn bằng dấu của tích y_i(wᵀx_i + b) và quy tắc cập nhật w += η y_i x_i kéo được trọng số về cả hai phía."
  },
  {
    "id": 152,
    "week": 7,
    "topic": "Quy tắc dự đoán Perceptron",
    "level": "nhan_biet",
    "question": "Theo quy ước trong bài thực hành Ngày 7, khi giá trị tuyến tính z = wᵀx + b = 0.0 (điểm nằm đúng trên siêu phẳng phân tách), hàm `perceptron_predict_raw` trả về nhãn nào?",
    "options": [
      "0",
      "+1 (theo ngưỡng z >= 0.0)",
      "-1",
      "NaN"
    ],
    "answer": 1,
    "explanation": "Cẩn thận: hàm `np.sign(0.0)` của NumPy trả về `0` (không thuộc {-1, +1})! Để nhất quán với quy ước nhị phân, bài tập dùng `np.where(scores >= 0.0, 1, -1)` nên z == 0 trả về +1."
  },
  {
    "id": 153,
    "week": 7,
    "topic": "Hàm mất mát Perceptron",
    "level": "nhan_biet",
    "question": "Hàm mất mát Perceptron Criterion trên tập M gồm các mẫu bị phân loại sai là biểu thức nào?",
    "options": [
      "L(w, b) = ∑_{i ∈ M} -y_i (wᵀx_i + b)",
      "L(w, b) = ∑_{i=1}^N (y_i - wᵀx_i)²",
      "L(w, b) = -(1/N) ∑ y_i ln(σ(wᵀx_i))",
      "L(w, b) = ∑_{i ∈ M} +y_i (wᵀx_i + b)"
    ],
    "answer": 0,
    "explanation": "Với mẫu bị đoán sai, y_i và (wᵀx_i + b) trái dấu nên tích của chúng âm, lấy dấu trừ thành -y_i(wᵀx_i + b) > 0. Hàm mất mát luôn ≥ 0 và bằng 0 khi không còn điểm nào sai."
  },
  {
    "id": 154,
    "week": 7,
    "topic": "Quy tắc cập nhật PLA",
    "level": "nhan_biet",
    "question": "Khi mẫu x_i bị Perceptron phân loại sai (y_hat_i ≠ y_i), trọng số w và bias b được cập nhật theo công thức nào?",
    "options": [
      "w ← w - η · y_i · x_i; b ← b - η · y_i",
      "w ← w + η · y_i · x_i; b ← b + η · y_i",
      "w ← w + η · x_i; b ← b + η",
      "Cập nhật cho mọi điểm kể cả điểm đoán đúng"
    ],
    "answer": 1,
    "explanation": "Vì gradient của L_i = -y_i(wᵀx_i + b) là ∇_w L_i = -y_i x_i và ∂L_i/∂b = -y_i, bước Gradient Descent trừ gradient biến dấu trừ thành dấu cộng: w += η y_i x_i, b += η y_i."
  },
  {
    "id": 155,
    "week": 7,
    "topic": "Siêu phẳng 2D",
    "level": "nhan_biet",
    "question": "Trong không gian 2 chiều, phương trình đường thẳng phân cách của Perceptron là w₀·x₁ + w₁·x₂ + b = 0. Khi w₁ ≠ 0, tọa độ x₂ tính theo x₁ bằng công thức nào?",
    "options": [
      "x₂ = (w₀·x₁ + b) / w₁",
      "x₂ = -(w₁·x₁ + b) / w₀",
      "x₂ = -(w₀·x₁ + b) / w₁",
      "x₂ = w₀·x₁ - b"
    ],
    "answer": 2,
    "explanation": "Chuyển vế w₁·x₂ = -(w₀·x₁ + b) rồi chia cho w₁ được x₂ = -(w₀·x₁ + b) / w₁. Khi |w₁| < 1e-12 (đường thẳng đứng) phải báo ValueError."
  },
  {
    "id": 156,
    "week": 7,
    "topic": "Định lý hội tụ PLA",
    "level": "nhan_biet",
    "question": "Theo Định lý hội tụ Novikoff, thuật toán PLA thuần túy chỉ được bảo đảm dừng với số lỗi bằng 0 trong điều kiện nào?",
    "options": [
      "Khi dữ liệu huấn luyện tách tuyến tính được (linearly separable)",
      "Khi tốc độ học η > 10",
      "Trên mọi tập dữ liệu kể cả XOR",
      "Khi số mẫu N là số chẵn"
    ],
    "answer": 0,
    "explanation": "Chỉ khi tồn tại ít nhất một siêu phẳng chia sạch hai lớp +1 và -1 (tách tuyến tính), PLA mới đảm bảo hội tụ sau hữu hạn bước cập nhật."
  },
  {
    "id": 157,
    "week": 7,
    "topic": "Thuật toán Pocket",
    "level": "nhan_biet",
    "question": "Thuật toán Pocket (bỏ túi) bổ sung bước nào vào PLA để đối phó với dữ liệu không tách tuyến tính?",
    "options": [
      "Dùng hàm Sigmoid thay cho hàm dấu",
      "Xóa bớt các điểm bị đoán sai ra khỏi dữ liệu",
      "Theo dõi số điểm sai trên toàn tập train và lưu lại bản sao (best_w, best_b) đạt số lỗi ít nhất từng thấy để trả về khi hết max_epochs",
      "Chạy PCA trước khi chạy Perceptron"
    ],
    "answer": 2,
    "explanation": "Vì PLA dao động mãi trên dữ liệu chồng lấn như sonar.all-data.csv, Pocket lưu lại kỷ lục ít lỗi nhất dọc đường đi để không trả về một nghiệm sửa vội kém chất lượng ở bước cuối."
  },
  {
    "id": 158,
    "week": 7,
    "topic": "Vector pháp tuyến",
    "level": "nhan_biet",
    "question": "Trong hình học, vector trọng số w có phương thế nào với siêu phẳng phân cách wᵀx + b = 0?",
    "options": [
      "Song song với siêu phẳng",
      "Bằng vector không",
      "Luôn đi qua gốc tọa độ và song song với trục x₁",
      "Vuông góc (pháp tuyến) với siêu phẳng và chỉ về phía nửa không gian lớp +1"
    ],
    "answer": 3,
    "explanation": "Với hai điểm bất kỳ x_A, x_B nằm trên mặt phẳng (wᵀx + b = 0), ta có wᵀ(x_A - x_B) = 0, chứng tỏ w vuông góc với mọi vector nằm trên siêu phẳng và hướng về phía wᵀx + b > 0."
  },
  {
    "id": 159,
    "week": 7,
    "topic": "Vì sao phải dùng {-1, +1}",
    "level": "thong_hieu",
    "question": "Điều gì sẽ xảy ra nếu giữ nguyên nhãn {0, 1} (như Logistic) nhưng lại dùng nguyên công thức cập nhật `w += eta * y_i * x_i` của PLA?",
    "options": [
      "Vẫn hoạt động bình thường",
      "Mỗi khi một mẫu lớp 0 bị đoán nhầm thành 1, đại lượng cập nhật η · 0 · x_i = 0 khiến w và b đứng im không bao giờ tự sửa cho lớp 0 được",
      "Trọng số sẽ tăng gấp đôi tốc độ hội tụ",
      "Không tính được z = wᵀx + b"
    ],
    "answer": 1,
    "explanation": "Nhãn 0 triệt tiêu hoàn toàn lượng cập nhật η·y_i·x_i. Chỉ với nhãn {-1, +1}, khi mẫu âm (-1) bị đoán sai, hệ số -1 mới kéo vector w quay ngược khỏi mẫu đó."
  },
  {
    "id": 160,
    "week": 7,
    "topic": "Chứng minh bước sửa lỗi PLA",
    "level": "thong_hieu",
    "question": "Khi mẫu x_i bị đoán sai và ta cập nhật w_mới = w + η y_i x_i, b_mới = b + η y_i (η > 0), tích y_i(w_mớiᵀ x_i + b_mới) thay đổi thế nào so với trước khi cập nhật?",
    "options": [
      "Giảm đi một lượng η(||x_i||₂² + 1)",
      "Giữ nguyên không đổi",
      "Luôn tăng thêm một lượng dương đúng bằng η(||x_i||₂² + 1) để kéo mẫu x_i về đúng phía",
      "Đổi dấu sang âm"
    ],
    "answer": 2,
    "explanation": "Thay vào cho y_i(w_mớiᵀ x_i + b_mới) = y_i(wᵀx_i + b) + η y_i²(||x_i||₂² + 1). Vì y_i² = (+1)² = (-1)² = 1, lượng cộng thêm luôn dương nên tiến dần vượt qua 0 về phía phân loại đúng."
  },
  {
    "id": 161,
    "week": 7,
    "topic": "Perceptron trên XOR",
    "level": "thong_hieu",
    "question": "Nếu chạy `fit_perceptron_pla` trên bài toán XOR 2D: (0,0), (1,1) mang nhãn -1 và (0,1), (1,0) mang nhãn +1 mà KHÔNG giới hạn `max_epochs`, chuyện gì sẽ xảy ra?",
    "options": [
      "Thuật toán dừng sau 4 epoch với 0 lỗi",
      "w tự động hội tụ về [0, 0]",
      "PLA tự động cong đường thẳng thành đường parabol để giải XOR",
      "Thuật toán lặp vô hạn (treo máy) vì 4 điểm XOR không tách tuyến tính được bởi bất kỳ đường thẳng nào"
    ],
    "answer": 3,
    "explanation": "Mọi đường thẳng trong mặt phẳng 2D không thể tách hai cặp chéo nhau của XOR. Khi chưa có Pocket và thiếu ngưỡng dừng `max_epochs`, số lỗi không bao giờ về 0 nên vòng lặp quay vô tận."
  },
  {
    "id": 162,
    "week": 7,
    "topic": "Bẫy copy tham chiếu trong Pocket",
    "level": "thong_hieu",
    "question": "Trong thuật toán Pocket, nếu viết `best_w = w` thay vì `best_w = w.copy()` rồi ở các bước sau cập nhật `w += eta * y * x`, lỗi gì xảy ra?",
    "options": [
      "`best_w` chỉ là tham chiếu trỏ cùng mảng NumPy với `w`, nên những cập nhật về sau ghi đè làm hỏng mất bộ trọng số kỷ lục đã lưu trong túi",
      "Không lỗi gì vì hai biến ở hai vùng nhớ khác nhau",
      "NumPy báo MemoryError",
      "Tốc độ hội tụ tăng gấp đôi"
    ],
    "answer": 0,
    "explanation": "Mảng NumPy là kiểu tham chiếu (mutable) và phép `w += ...` sửa trực tiếp tại chỗ (in-place). Không gọi `.copy()` thì `best_w` luôn biến thành `w` cuối cùng, vô hiệu hóa Pocket."
  },
  {
    "id": 163,
    "week": 7,
    "topic": "So sánh PLA và Logistic Regression",
    "level": "thong_hieu",
    "question": "So sánh sự khác nhau khi cập nhật giữa Perceptron (PLA) và Logistic Regression trong quá trình huấn luyện:",
    "options": [
      "PLA cập nhật dựa trên mọi điểm kể cả điểm đoán đúng",
      "PLA chỉ cập nhật khi mẫu bị dự đoán sai (y_hat_i ≠ y_i), còn Logistic Regression cập nhật dựa trên độ chênh xác suất (p_i - y_i) trên tất cả các mẫu",
      "Logistic Regression không tìm được siêu phẳng tuyến tính",
      "PLA dùng Binary Cross-Entropy"
    ],
    "answer": 1,
    "explanation": "Perceptron đứng yên khi điểm đã qua ngưỡng đúng, còn Logistic Regression vẫn tiếp tục điều chỉnh đường phân tách để đẩy xác suất các điểm đúng ngày càng tự tin hơn về gần 0 và 1."
  },
  {
    "id": 164,
    "week": 7,
    "topic": "Đếm lỗi nhất quán",
    "level": "thong_hieu",
    "question": "Vì sao trong `count_misclassified`, ta nên so sánh `perceptron_predict_raw(X, w, b) != y_pm` thay vì kiểm tra `y_pm * (X @ w + b) <= 0`?",
    "options": [
      "Vì tại biên z = 0.0 và y_pm = +1, tích bằng 0 (≤ 0) nhưng `perceptron_predict_raw` lại đang đoán đúng là +1",
      "Vì phép nhân mất nhiều bộ nhớ",
      "Vì y_pm có thể bằng 2",
      "Hai biểu thức cho kết quả hoàn toàn giống hệt tại mọi z"
    ],
    "answer": 0,
    "explanation": "Khi z = 0.0 và y_pm = +1, hàm dự đoán (>= 0.0) trả về +1 khớp nhãn thật (không sai). Nhưng phép kiểm tra `<= 0` lại đếm nhầm điểm này vào tập sai, gây lệch logic."
  },
  {
    "id": 165,
    "week": 7,
    "topic": "Chuẩn hóa trước PLA",
    "level": "thong_hieu",
    "question": "Trên dữ liệu thực tế như sonar.all-data.csv hoặc framingham.csv có cột tuổi (30 đến 70) và cột cholesterol (150 đến 500), vì sao vẫn nên chuẩn hóa Z-score (fit trên train) trước khi chạy `fit_perceptron_pla`?",
    "options": [
      "Để loại bỏ biến bias b",
      "Vì PLA không chấp nhận số dương",
      "Vì chuẩn hóa biến dữ liệu không tách tuyến tính thành tách tuyến tính tuyệt đối",
      "Vì Z-score giúp bước cập nhật w += η y x cân bằng giữa các chiều, tránh chiều thang đo lớn làm vector pháp tuyến giật lắc mạnh và giúp Pocket tìm nghiệm ổn định hơn"
    ],
    "answer": 3,
    "explanation": "Khi một chiều có giá trị gấp hàng chục lần chiều khác, mỗi lần cộng y·x làm chiều lớn nhảy vọt quá mạnh so với chiều nhỏ; chuẩn hóa đưa mọi chiều về cùng thang giúp siêu phẳng hội tụ mượt hơn."
  },
  {
    "id": 166,
    "week": 7,
    "topic": "to_pm_one",
    "level": "van_dung_thap",
    "question": "Hàm `to_pm_one(['M', 'R', 'M', 'R'], pos_label='M')` và `to_pm_one([0, 1, 0], pos_label=1)` trả về hai mảng `int64` nào?",
    "options": [
      "[1, 0, 1, 0] và [0, 1, 0]",
      "['+1', '-1', '+1', '-1'] và [-1, 1, -1]",
      "[-1, 1, -1, 1] và [1, -1, 1]",
      "[1, -1, 1, -1] và [-1, 1, -1]"
    ],
    "answer": 3,
    "explanation": "Mọi phần tử bằng `pos_label` chuyển thành +1, mọi phần tử khác chuyển thành -1, ép kiểu về số nguyên `np.int64`."
  },
  {
    "id": 167,
    "week": 7,
    "topic": "perceptron_predict_raw",
    "level": "van_dung_thap",
    "question": "Cho w = [1.0, 0.0], b = 0.0 và 3 điểm X = [[0.0, 0.0], [2.0, 1.0], [-2.0, 0.0]]. Kết quả của `perceptron_predict_raw(X, w, b)` là gì?",
    "options": [
      "[0, 1, -1]",
      "[1, 1, -1]",
      "[-1, 1, -1]",
      "[1, 0, -1]"
    ],
    "answer": 1,
    "explanation": "Giá trị z lần lượt là [0.0, 2.0, -2.0]. Áp quy tắc z >= 0.0 → +1 và z < 0.0 → -1 cho ra [1, 1, -1]."
  },
  {
    "id": 168,
    "week": 7,
    "topic": "count_misclassified",
    "level": "van_dung_thap",
    "question": "Cho 4 điểm [[1, 1], [2, 2], [-1, -1], [0.5, 0.5]] với nhãn thật y_pm = [1, 1, -1, -1], và bộ trọng số w = [1.0, 1.0], b = 0.0. Số mẫu phân loại sai bằng bao nhiêu?",
    "options": [
      "0",
      "1",
      "2",
      "3"
    ],
    "answer": 1,
    "explanation": "Điểm z lần lượt là [2, 4, -2, 1] → dự đoán [1, 1, -1, 1]. So với y_pm = [1, 1, -1, -1], chỉ sai đúng điểm cuối cùng [0.5, 0.5] nên kết quả là 1."
  },
  {
    "id": 169,
    "week": 7,
    "topic": "Đường phân tách 2D",
    "level": "van_dung_thap",
    "question": "Cho đường phân chia w = [2.0, 4.0], b = -8.0 (tức 2x₁ + 4x₂ - 8 = 0). Với các hoành độ x₁ = [0.0, 2.0, 4.0], hàm `decision_boundary_2d` trả về x₂ bằng bao nhiêu?",
    "options": [
      "[-2.0, -1.0, 0.0]",
      "[2.0, 1.0, 0.0]",
      "[4.0, 2.0, 0.0]",
      "[8.0, 4.0, 0.0]"
    ],
    "answer": 1,
    "explanation": "Áp dụng x₂ = -(w₀ x₁ + b) / w₁ = -(2x₁ - 8) / 4 = 2 - 0.5 x₁. Lần lượt tại x₁ = 0, 2, 4 cho x₂ = [2.0, 1.0, 0.0]."
  },
  {
    "id": 170,
    "week": 7,
    "topic": "1 bước cập nhật PLA",
    "level": "van_dung_thap",
    "question": "Khởi tạo w = [0, 0], b = 0, η = 1.0. Duyệt lần lượt mẫu 1 (x₁ = [1, 1], y₁ = +1) rồi mẫu 2 (x₂ = [-1, -1], y₂ = -1). Sau khi duyệt xong cả hai mẫu (1 epoch đầu), (w, b) bằng bao nhiêu?",
    "options": [
      "w = [0, 0], b = 0",
      "w = [1, 1], b = -1",
      "w = [-1, -1], b = +1",
      "w = [2, 2], b = 0"
    ],
    "answer": 1,
    "explanation": "Mẫu 1 có z = 0 → đoán +1 (đúng), giữ nguyên w=[0,0], b=0. Sang mẫu 2: z = 0 → đoán +1 (sai vì y₂ = -1), cập nhật w = [0,0] + (-1)[-1,-1] = [1, 1], b = 0 + (-1) = -1."
  },
  {
    "id": 171,
    "week": 7,
    "topic": "Đường thẳng đứng 2D",
    "level": "van_dung_thap",
    "question": "Khi gọi `decision_boundary_2d(w=np.array([1.0, 0.0]), b=-2.0, x1_vals=np.array([0.0, 1.0]))`, chuyện gì phải xảy ra?",
    "options": [
      "Trả về [2.0, 2.0]",
      "Trả về [inf, inf]",
      "Phát sinh ngoại lệ ValueError vì w[1] = 0 biểu diễn đường thẳng đứng x₁ = 2 không thể viết thành hàm của x₂ theo x₁",
      "Trả về [0.0, 0.0]"
    ],
    "answer": 2,
    "explanation": "Khi w[1] gần 0 (< 1e-12), đường phân cách là x₁ = -b/w₀ thẳng đứng song song trục tung. Hàm kiểm tra và raise ValueError để tránh chia cho 0."
  },
  {
    "id": 172,
    "week": 7,
    "topic": "Bẫy hội tụ trên epoch đầu",
    "level": "van_dung_cao",
    "question": "Tiếp tục câu 170: sau epoch 1 ta thu được w = [1, 1], b = -1. Vì sao sang epoch 2 thuật toán dừng ngay và báo `converged = True`?",
    "options": [
      "Vì đã chạm giới hạn max_epochs = 2",
      "Vì ở epoch 2: với x₁=[1,1] cho z = 1+1-1 = 1 ≥ 0 (+1, đúng) và với x₂=[-1,-1] cho z = -1-1-1 = -3 < 0 (-1, đúng), không còn cập nhật nào (updates_in_epoch == 0)",
      "Vì trọng số vượt quá 1",
      "Vì b âm nên dừng"
    ],
    "answer": 1,
    "explanation": "Khi đi hết trọn 1 epoch (duyệt hết N mẫu) mà không xảy ra bất kỳ cập nhật nào (hoặc count_misclassified == 0), tất cả N mẫu đã được phân loại đúng nên PLA hội tụ và thoát vòng lặp."
  },
  {
    "id": 173,
    "week": 7,
    "topic": "Mở rộng bias với X_bar",
    "level": "van_dung_cao",
    "question": "Trong notebook tuần 7 đôi khi gộp bias thành x_bar = [1, x₁, x₂]ᵀ và cập nhật w_bar += η y x_bar (η = 1). Nếu mẫu sai có x = [3, -4] và y = -1, độ biến thiên Δ(y · w_barᵀ x_bar) sau một lần cập nhật là bao nhiêu?",
    "options": [
      "Tăng thêm 3² + (-4)² = 25",
      "Tăng thêm 1² + 3² + (-4)² = 26",
      "Tăng thêm 3 + (-4) = -1",
      "Giảm đi 26"
    ],
    "answer": 1,
    "explanation": "Vì x_bar = [1, 3, -4] có chuẩn bình phương ||x_bar||₂² = 1² + 3² + (-4)² = 26 (bằng đúng ||x||₂² + 1), tích y · w_barᵀ x_bar tăng thêm đúng η(||x||₂² + 1) = 26."
  },
  {
    "id": 174,
    "week": 7,
    "topic": "Ảnh hưởng của thứ tự duyệt & seed",
    "level": "van_dung_cao",
    "question": "Với một tập dữ liệu tách tuyến tính được có khoảng hở rộng giữa hai lớp, nếu thay đổi `seed` xáo trộn mẫu trong `fit_perceptron_pla` thì kết quả (w, b) thu được thế nào?",
    "options": [
      "Luôn hội tụ về duy nhất đúng một bộ (w, b) bất kể thứ tự duyệt",
      "Chỉ b thay đổi còn w giữ nguyên tuyệt đối",
      "Thay đổi seed làm PLA không bao giờ hội tụ",
      "PLA vẫn hội tụ đạt 0 lỗi, nhưng mặt phẳng (w, b) tìm được có thể khác nhau tùy thứ tự duyệt mẫu sai đầu tiên (tồn tại vô số siêu phẳng tách sạch hai lớp)"
    ],
    "answer": 3,
    "explanation": "Khác với Logistic Regression có một cực tiểu duy nhất của hàm lồi Cross-Entropy, PLA dừng ngay khi vừa đạt 0 lỗi; giữa hai lớp có vô số siêu phẳng đạt 0 lỗi nên thứ tự duyệt quyết định nghiệm dừng."
  },
  {
    "id": 175,
    "week": 7,
    "topic": "Thay đổi learning rate η khi khởi tạo 0",
    "level": "van_dung_cao",
    "question": "Nếu giữ nguyên thứ tự duyệt mẫu, khởi tạo w = 0, b = 0, và thay η = 1.0 bằng η = 0.01 trong PLA thuần (không L₂), ranh giới quyết định cuối cùng thay đổi ra sao?",
    "options": [
      "Mô hình bị phân kỳ không hội tụ được",
      "Ranh giới xoay vuông góc 90 độ",
      "Số lần cập nhật giảm 100 lần",
      "Không đổi về vị trí hình học, mọi trọng số (w, b) chỉ bị co tỷ lệ 0.01 lần nên dấu của (wᵀx + b) vẫn hệt như khi dùng η = 1.0"
    ],
    "answer": 3,
    "explanation": "Khi khởi tạo bằng 0, ở mọi bước w và b đều là tổ hợp tuyến tính nhân chung hằng số η > 0. Nhân cả (w, b) với hằng số dương không đổi dấu của wᵀx + b nên đường đi và số lỗi từng bước hoàn toàn giống nhau."
  },
  {
    "id": 176,
    "week": 8,
    "topic": "Hàm kích hoạt ReLU",
    "level": "nhan_biet",
    "question": "Công thức hàm ReLU(z) và đạo hàm của nó lần lượt là gì?",
    "options": [
      "ReLU(z) = max(0, z); đạo hàm bằng 1 khi z > 0 và bằng 0 khi z ≤ 0",
      "ReLU(z) = 1 / (1 + e^(-z)); đạo hàm bằng z(1 - z)",
      "ReLU(z) = tanh(z); đạo hàm bằng 1 - z²",
      "ReLU(z) = |z|; đạo hàm luôn bằng 1"
    ],
    "answer": 0,
    "explanation": "ReLU cho đi thẳng mọi giá trị dương (độ dốc = 1) và chặn tất cả giá trị không dương về 0 (đạo hàm = 0 khi z ≤ 0)."
  },
  {
    "id": 177,
    "week": 8,
    "topic": "Quy ước cột Tuần 8",
    "level": "nhan_biet",
    "question": "Theo quy ước ma trận cột của bài giảng và bài thực hành Tuần 8 (d₀ đặc trưng, d₁ nơ-ron ẩn, C lớp, N mẫu), shape của X_col, W1, b1, W2, b2 lần lượt là gì?",
    "options": [
      "X_col (N, d₀), W1 (d₀, d₁), b1 (d₁,), W2 (d₁, C), b2 (C,)",
      "X_col (d₀, N), W1 (d₁, d₀), b1 (1, d₁), W2 (C, d₁), b2 (1, C)",
      "X_col (d₀, N), W1 (d₀, d₁), b1 (d₁, 1), W2 (d₁, C), b2 (C, 1)",
      "X_col (N, d₀), W1 (d₁, d₀), b1 (d₁, 1), W2 (C, d₁), b2 (C, 1)"
    ],
    "answer": 2,
    "explanation": "Với X_col mỗi cột là 1 mẫu (d₀, N), ta tính Z1 = W1ᵀ @ X_col + b1 nên W1 shape (d₀, d₁) và b1 shape (d₁, 1); tương tự Z2 = W2ᵀ @ A1 + b2 nên W2 shape (d₁, C) và b2 shape (C, 1)."
  },
  {
    "id": 178,
    "week": 8,
    "topic": "Lan truyền thuận ANN",
    "level": "nhan_biet",
    "question": "Trong `ann_forward(X_col, params)` theo quy ước cột `(C, N)`, Softmax ở tầng ra tính chuẩn hóa theo trục nào?",
    "options": [
      "axis=0 với keepdims=True (tổng mỗi cột trên C lớp bằng 1.0)",
      "axis=1 với keepdims=True (tổng mỗi hàng trên N mẫu bằng 1.0)",
      "axis=None (tổng toàn bộ ma trận bằng 1.0)",
      "Không dùng Softmax ở tầng ra đa lớp"
    ],
    "answer": 0,
    "explanation": "Ở ma trận Z2 shape (C, N), mỗi cột là 1 mẫu và C hàng là C lớp. Do đó phải lấy max và sum theo `axis=0, keepdims=True` để tổng xác suất các lớp của từng mẫu bằng 1.0."
  },
  {
    "id": 179,
    "week": 8,
    "topic": "Phá vỡ đối xứng",
    "level": "nhan_biet",
    "question": "Trong `init_ann_params`, ta khởi tạo W1, W2 và b1, b2 như thế nào?",
    "options": [
      "Khởi tạo toàn bộ W1, W2, b1, b2 bằng 0.0",
      "Khởi tạo W1, W2 ngẫu nhiên nhỏ `0.01 * rng.standard_normal(...)` và b1, b2 bằng 0.0",
      "Khởi tạo W1 = 100.0 để học nhanh hơn",
      "Khởi tạo b1 ngẫu nhiên lớn, W1 bằng 0.0"
    ],
    "answer": 1,
    "explanation": "W1 và W2 bắt buộc phải khởi tạo khác nhau ngẫu nhiên nhỏ (0.01 * chuẩn tắc) để phá vỡ đối xứng, còn bias b1, b2 an toàn khởi tạo bằng 0.0."
  },
  {
    "id": 180,
    "week": 8,
    "topic": "Sai số tầng ra Backprop",
    "level": "nhan_biet",
    "question": "Trong `ann_loss_and_backward` với ma trận cột `(C, N)`, sai số E2 = ∂L / ∂Z2 ở logit tầng ra bằng công thức nào?",
    "options": [
      "(Yhat - Y_onehot_col) / N",
      "Yhat - Y_onehot_col (không chia N)",
      "(Y_onehot_col - Yhat) / C",
      "W2 @ (Yhat - Y_onehot_col)"
    ],
    "answer": 0,
    "explanation": "Vì Cross-Entropy đã lấy trung bình chia N, đạo hàm theo từng phần tử logit Z2 cũng mang hệ số 1/N: E2 = (Yhat - Y_onehot_col) / N."
  },
  {
    "id": 181,
    "week": 8,
    "topic": "Công thức đạo hàm tầng ra & ẩn",
    "level": "nhan_biet",
    "question": "Từ E2 shape (C, N) và E1 shape (d₁, N), hai công thức tính đạo hàm trọng số dW2 (shape (d₁, C)) và dW1 (shape (d₀, d₁)) là cặp nào?",
    "options": [
      "dW2 = A1 @ E2ᵀ + l2·W2; dW1 = X_col @ E1ᵀ + l2·W1",
      "dW2 = E2 @ A1ᵀ + l2·W2; dW1 = E1 @ X_colᵀ + l2·W1",
      "dW2 = A1ᵀ @ E2; dW1 = X_colᵀ @ E1",
      "dW2 = W2 @ E2; dW1 = W1 @ E1"
    ],
    "answer": 0,
    "explanation": "Kiểm tra kích thước: A1 (d₁, N) nhân E2ᵀ (N, C) cho đúng shape (d₁, C) của W2; X_col (d₀, N) nhân E1ᵀ (N, d₁) cho đúng shape (d₀, d₁) của W1."
  },
  {
    "id": 182,
    "week": 8,
    "topic": "Tích hợp Dự đoán ANN",
    "level": "nhan_biet",
    "question": "Hàm `predict_ann(X_col, params)` trả về chỉ số lớp dự đoán (shape (N,)) từ Yhat shape (C, N) bằng câu lệnh nào?",
    "options": [
      "np.argmax(Yhat, axis=1)",
      "np.round(Yhat)",
      "np.max(Yhat, axis=0)",
      "np.argmax(Yhat, axis=0)"
    ],
    "answer": 3,
    "explanation": "Mỗi cột trong Yhat (shape (C, N)) chứa xác suất C lớp của 1 mẫu, nên `np.argmax(Yhat, axis=0)` lấy chỉ số hàng (lớp) cao nhất cho từng cột, trả về mảng 1D shape (N,)."
  },
  {
    "id": 183,
    "week": 8,
    "topic": "Hàm Tanh",
    "level": "nhan_biet",
    "question": "Miền giá trị và đạo hàm của hàm kích hoạt Tanh(z) là gì?",
    "options": [
      "Miền (-1, 1), đạo hàm 1 - tanh²(z)",
      "Miền (0, 1), đạo hàm 1 - tanh(z)",
      "Miền [0, +∞), đạo hàm tanh(z)",
      "Miền (-1, 1), đạo hàm 1 + tanh²(z)"
    ],
    "answer": 0,
    "explanation": "Tanh nén mọi số thực vào khoảng đối xứng (-1, 1) quanh 0 và có đạo hàm chính xác bằng 1 - tanh²(z)."
  },
  {
    "id": 184,
    "week": 8,
    "topic": "Vì sao phải có hàm phi tuyến",
    "level": "thong_hieu",
    "question": "Nếu xếp hai tầng tuyến tính liên tiếp A1 = W1ᵀ X + b1 và Z2 = W2ᵀ A1 + b2 mà KHÔNG đặt hàm kích hoạt phi tuyến ở giữa, hệ quả là gì?",
    "options": [
      "Mạng vẫn giải được bài toán XOR và dữ liệu xoắn ốc Spiral",
      "Hai tầng gộp lại thành đúng một phép biến đổi tuyến tính duy nhất (W1 W2)ᵀ X + (W2ᵀ b1 + b2), sức biểu diễn không hơn gì mạng 1 tầng và bất lực trước XOR/Spiral",
      "Số tham số tự động giảm về 0",
      "Backpropagation không tính được đạo hàm"
    ],
    "answer": 1,
    "explanation": "Tổ hợp các phép biến đổi tuyến tính vẫn chỉ là tuyến tính. Hàm phi tuyến như ReLU bẻ gãy sự suy biến đó, cho phép mạng uốn ranh giới phân tách dữ liệu xoắn ốc phi tuyến."
  },
  {
    "id": 185,
    "week": 8,
    "topic": "Symmetry Breaking (khởi tạo 0)",
    "level": "thong_hieu",
    "question": "Chuyện gì xảy ra nếu khởi tạo toàn bộ ma trận W1 = 0 và W2 = 0 trong mạng MLP có d₁ = 64 nơ-ron ẩn?",
    "options": [
      "64 nơ-ron sẽ học nhanh hơn vì bắt đầu từ gốc 0",
      "Hàm Softmax báo lỗi ZeroDivisionError",
      "Mọi nơ-ron tầng ẩn nhận cùng đầu vào, phát sinh cùng gradient và cập nhật giống hệt nhau mãi mãi, khiến 64 nơ-ron chỉ có tác dụng bằng 1 nơ-ron duy nhất",
      "Đầu ra luôn trả về nhãn lớp cuối cùng"
    ],
    "answer": 2,
    "explanation": "Đây là bài toán phá vỡ đối xứng: nếu mọi trọng số giống hệt nhau (= 0), tính đối xứng kéo dài qua mọi bước cập nhật và các nơ-ron ẩn không bao giờ học được các đặc trưng khác nhau."
  },
  {
    "id": 186,
    "week": 8,
    "topic": "Dying ReLU vs Vanishing Sigmoid",
    "level": "thong_hieu",
    "question": "So sánh nhược điểm chính của ReLU và Sigmoid khi dùng ở tầng ẩn của mạng nơ-ron:",
    "options": [
      "Cả hai đều không có đạo hàm ở z > 0",
      "ReLU luôn cho xác suất đầu ra lớn hơn 1",
      "Sigmoid có đạo hàm bằng 1 ở mọi điểm",
      "Sigmoid bão hòa triệt tiêu gradient ở cả hai đầu âm/dương lớn (σ'(z) ≈ 0), còn ReLU giữ gradient = 1 với z > 0 nhưng nếu z ≤ 0 thì nơ-ron bị tắt hoàn toàn (dying ReLU)"
    ],
    "answer": 3,
    "explanation": "Sigmoid có σ'(z) tối đa chỉ 0.25 và tiến rất gần 0 khi |z| > 5. ReLU giải quyết bão hòa ở phần dương nhưng những nơ-ron luôn nhận z ≤ 0 có gradient = 0 nên ngừng học."
  },
  {
    "id": 187,
    "week": 8,
    "topic": "Lỗi không copy trong relu_backward",
    "level": "thong_hieu",
    "question": "Trong `relu_backward(dA, Z)`, nếu viết trực tiếp `dA[Z <= 0] = 0.0; return dA` mà quên tạo bản sao (`copy=True`), lỗi âm thầm nào xảy ra?",
    "options": [
      "Hàm `relu_backward` không tính đúng trên Z âm",
      "Mảng trả về biến thành kiểu số nguyên",
      "Mảng `dA` gốc truyền từ bên ngoài vào bị ghi đè mất các phần tử tại vị trí Z ≤ 0, làm hỏng dữ liệu caller nếu còn tái sử dụng",
      "Kết quả sai dấu âm/dương"
    ],
    "answer": 2,
    "explanation": "Mảng NumPy truyền theo tham chiếu nên gán `dA[...] = 0.0` sửa thẳng bộ nhớ gốc. Tạo `dZ = np.array(dA, dtype=np.float64, copy=True)` trước khi lọc bảo toàn toàn vẹn biến ngoài."
  },
  {
    "id": 188,
    "week": 8,
    "topic": "Quên keepdims ở db1, db2",
    "level": "thong_hieu",
    "question": "Trong `ann_loss_and_backward` với b1 shape (d₁, 1), nếu tính nhầm `db1 = np.sum(E1, axis=1)` mà quên `keepdims=True`, bug gì nổ ra ngay ở bước `b1 -= lr * db1`?",
    "options": [
      "db1 sẽ thành shape (1, d₁) nhưng vẫn đúng",
      "Chỉ làm chậm tốc độ chạy",
      "db1 bị co thành mảng 1D shape (d₁,), khiến phép trừ `(d₁, 1) - (d₁,)` bị NumPy broadcast thành ma trận vuông `(d₁, d₁)` và phá vỡ hoàn toàn kiến trúc mạng!",
      "Không lỗi gì cả"
    ],
    "answer": 2,
    "explanation": "Đây là bẫy broadcast kinh điển nhất trong NumPy: shape `(d₁, 1)` trừ shape `(d₁,)` tạo ma trận `(d₁, d₁)` theo tích Descartes! Luôn truyền `keepdims=True` để db1 giữ shape `(d₁, 1)` và db2 giữ `(C, 1)`."
  },
  {
    "id": 189,
    "week": 8,
    "topic": "Truyền ngược qua tầng ẩn",
    "level": "thong_hieu",
    "question": "Trong bước Backprop `E1_act = W2 @ E2` rồi `E1 = relu_backward(E1_act, Z1)`, vì sao phải truyền thêm `cache['Z1']` từ Forward sang Backward?",
    "options": [
      "Để tính Softmax lần thứ hai",
      "Để cộng Z1 vào trọng số W2",
      "Để biết nơ-ron nào ở tầng ẩn đã bật (`Z1 > 0`, cho gradient đi qua) và nơ-ron nào bị tắt (`Z1 ≤ 0`, khóa gradient bằng 0)",
      "Để tính độ chính xác Accuracy"
    ],
    "answer": 2,
    "explanation": "Đạo hàm của ReLU phụ thuộc vào dấu của tiền kích hoạt Z1 (Z1 > 0 → 1, Z1 ≤ 0 → 0). Nếu không lưu Z1 trong cache lúc Forward, lúc đi ngược ta không biết cổng nào đang mở."
  },
  {
    "id": 190,
    "week": 8,
    "topic": "GradCheck trong MLP",
    "level": "thong_hieu",
    "question": "Khi chạy Numerical Gradient Check cho cả 4 tham số (dW1, db1, dW2, db2), phát hiện dW2 và db2 đúng (sai lệch < 10⁻⁷) nhưng dW1 và db1 lệch lớn (~10⁻¹). Nguyên nhân nằm ở đâu?",
    "options": [
      "Ở tầng ra (Softmax hoặc Cross-Entropy)",
      "Ở dữ liệu đầu vào X_col",
      "Ở bước truyền ngược qua tầng ẩn (W2 @ E2, mặt nạ ReLU `relu_backward(..., Z1)`, hoặc phép tính dW1, db1)",
      "Do `eps = 1e-6` quá nhỏ"
    ],
    "answer": 2,
    "explanation": "Vì dW2, db2 tính trực tiếp từ E2 đã đúng nên lỗi chắc chắn nằm ở nhánh đi xuống tầng ẩn phía sau: nhầm `A1` thành `Z1` trong relu_backward, nhầm `W2.T` thành `W2`, hoặc thiếu `+ l2 * W1`."
  },
  {
    "id": 191,
    "week": 8,
    "topic": "ReLU xuôi & ngược",
    "level": "van_dung_thap",
    "question": "Cho Z = [[-2.0, 0.0, 3.0], [1.0, -0.5, 4.0]] và dA = [[5, 5, 5], [5, 5, 5]]. Kết quả của `relu(Z)` và `relu_backward(dA, Z)` lần lượt là gì?",
    "options": [
      "relu: [[-2, 0, 3], [1, -0.5, 4]]; relu_backward: [[5, 5, 5], [5, 5, 5]]",
      "relu: [[0, 0, 3], [1, 0, 4]]; relu_backward: [[0, 5, 5], [5, 0, 5]]",
      "relu: [[0, 0, 3], [1, 0, 4]]; relu_backward: [[0, 0, 5], [5, 0, 5]]",
      "relu: [[0, 0, 1], [1, 0, 1]]; relu_backward: [[0, 0, 1], [1, 0, 1]]"
    ],
    "answer": 2,
    "explanation": "Phần tử Z ≤ 0 (gồm -2.0, 0.0, -0.5) đều bị chặn về 0.0 ở cả `relu(Z)` lẫn mặt nạ `relu_backward(dA, Z)`. Các vị trí dương giữ nguyên."
  },
  {
    "id": 192,
    "week": 8,
    "topic": "Kích thước tham số MLP",
    "level": "van_dung_thap",
    "question": "Mạng MLP có d₀ = 4 đặc trưng đầu vào (như Iris), d₁ = 16 nơ-ron tầng ẩn, và C = 3 lớp đầu ra. Tổng số tham số cần học (gồm toàn bộ phần tử trong W1, b1, W2, b2) là bao nhiêu?",
    "options": [
      "4 × 16 + 16 × 3 = 112",
      "4 × 3 + 16 = 28",
      "4 + 16 + 3 = 23",
      "4 × 16 + 16 + 16 × 3 + 3 = 131"
    ],
    "answer": 3,
    "explanation": "W1 có 4×16 = 64, b1 có 16, W2 có 16×3 = 48, b2 có 3. Cộng tất cả: 64 + 16 + 48 + 3 = 131 tham số."
  },
  {
    "id": 193,
    "week": 8,
    "topic": "Forward pass 1 mẫu",
    "level": "van_dung_thap",
    "question": "Với ví dụ nhỏ 1 mẫu X = [[1], [-1]], b1 = [0, 0]ᵀ, b2 = [0, 0]ᵀ, W1 = [[1, 1], [-1, 2]], W2 = [[1, 0], [0, 1]], cặp vector (Z1, A1) sau tầng ẩn bằng bao nhiêu?",
    "options": [
      "Z1 = [[-2], [1]], A1 = [[0], [1]]",
      "Z1 = [[0], [-3]], A1 = [[0], [0]]",
      "Z1 = [[2], [-1]], A1 = [[2], [-1]]",
      "Z1 = [[2], [-1]], A1 = [[2], [0]]"
    ],
    "answer": 3,
    "explanation": "W1ᵀ @ X = [[1, -1], [1, 2]] @ [[1], [-1]] = [[1×1 + (-1)(-1)], [1×1 + 2(-1)]] = [[2], [-1]]. Qua ReLU chặn -1 về 0 cho A1 = [[2], [0]]."
  },
  {
    "id": 194,
    "week": 8,
    "topic": "Softmax ở tầng ra",
    "level": "van_dung_thap",
    "question": "Tiếp tục ví dụ câu 193, từ A1 = [[2], [0]] và W2 = I₂, b2 = 0 cho Z2 = [[2], [0]]. Xác suất Softmax Yhat (với e² ≈ 7.389, e⁰ = 1) và Loss Cross-Entropy nếu nhãn thật là lớp 0 bằng bao nhiêu?",
    "options": [
      "Yhat ≈ [0.5000, 0.5000]ᵀ, Loss ≈ 0.6931",
      "Yhat ≈ [0.8808, 0.1192]ᵀ, Loss ≈ 0.1269",
      "Yhat ≈ [0.7311, 0.2689]ᵀ, Loss ≈ 0.3133",
      "Yhat ≈ [0.1192, 0.8808]ᵀ, Loss ≈ 2.1269"
    ],
    "answer": 1,
    "explanation": "Tổng 7.389 + 1 = 8.389 → Yhat₀ = 7.389 / 8.389 ≈ 0.8808; Yhat₁ = 1 / 8.389 ≈ 0.1192. Loss = -ln(0.8808) ≈ 0.1269."
  },
  {
    "id": 195,
    "week": 8,
    "topic": "Backprop dW1 khi nơ-ron ẩn tắt",
    "level": "van_dung_thap",
    "question": "Tiếp tục câu 194 (X = [[1], [-1]], Z1 = [[2], [-1]], A1 = [[2], [0]], W2 = I₂, E2 = [[-0.1192], [0.1192]]). Tính cột thứ 2 của ma trận đạo hàm dW1 (ứng với nơ-ron ẩn 2) khi l2 = 0.",
    "options": [
      "[0.0, 0.0]ᵀ vì Z1[1] = -1 ≤ 0 nên ReLU khóa gradient tại nơ-ron ẩn 2 bằng 0",
      "[0.1192, -0.1192]ᵀ",
      "[-0.2384, 0.2384]ᵀ",
      "[1.0, -1.0]ᵀ"
    ],
    "answer": 0,
    "explanation": "E1_act = W2 @ E2 = [[-0.1192], [0.1192]], nhưng khi đi qua `relu_backward(E1_act, Z1)` thì Z1[1] = -1 ≤ 0 nên E1[1] = 0.0. Vì vậy cột 2 của dW1 = X @ E1ᵀ toàn số 0."
  },
  {
    "id": 196,
    "week": 8,
    "topic": "predict_ann",
    "level": "van_dung_thap",
    "question": "Cho mạng 2 tầng có W1 = I₃, W2 = I₃, b1 = 0, b2 = 0. Đầu vào 3 mẫu dạng cột X_col = [[5, 0, 1], [1, 1, 4], [0, 6, 0]]. Kết quả của `predict_ann(X_col, params)` là mảng nào?",
    "options": [
      "[1, 2, 0]",
      "[5, 6, 4]",
      "[0, 1, 2]",
      "[0, 2, 1]"
    ],
    "answer": 3,
    "explanation": "Mọi phần tử X_col đều ≥ 0 và W1=W2=I₃ nên Z2 = X_col. Lấy argmax theo cột (axis=0): cột 0 lớn nhất ở hàng 0 (5), cột 1 ở hàng 2 (6), cột 2 ở hàng 1 (4) → [0, 2, 1]."
  },
  {
    "id": 197,
    "week": 8,
    "topic": "Tổng quát hóa shape với batch",
    "level": "van_dung_cao",
    "question": "Một bài toán có d₀ = 3, d₁ = 5, C = 4, N = 2 mẫu nên X_col có shape (3, 2). Sau khi chạy `Yhat, cache = ann_forward(X_col, params)`, shape đúng của bộ tứ (Yhat, cache['Z1'], cache['A1'], cache['Z2']) lần lượt là gì?",
    "options": [
      "(2, 4), (2, 5), (2, 5), (2, 4)",
      "(4, 5), (5, 3), (5, 3), (4, 2)",
      "(4, 2), (5, 2), (5, 2), (4, 2)",
      "(3, 2), (5, 2), (5, 2), (4, 2)"
    ],
    "answer": 2,
    "explanation": "Tất cả ma trận kích hoạt trung gian đều có số cột bằng đúng N = 2 mẫu, còn số hàng bằng số nơ-ron của tầng đó: Z1 và A1 là (d₁, N) = (5, 2); Z2 và Yhat là (C, N) = (4, 2)."
  },
  {
    "id": 198,
    "week": 8,
    "topic": "Chứng minh sai phân trong Backprop",
    "level": "van_dung_cao",
    "question": "Nếu một trọng số W2[j, c] trong mạng MLP gây tăng Cross-Entropy thêm 0.0002 khi ta nhích W2[j, c] lên +1e-5 và giảm Cross-Entropy đi 0.0002 khi nhích -1e-5, giá trị chính xác của đạo hàm giải tích grads['dW2'][j, c] phải gần bằng bao nhiêu?",
    "options": [
      "0.0002",
      "10.0",
      "20.0",
      "0.02"
    ],
    "answer": 2,
    "explanation": "Áp công thức sai phân trung tâm: (L(+ε) - L(-ε)) / (2ε) = (+0.0002 - (-0.0002)) / (2 × 1e-5) = 0.0004 / 0.00002 = 20.0."
  },
  {
    "id": 199,
    "week": 8,
    "topic": "Hiệu ứng L2 trên Loss vs Gradient trong ANN",
    "level": "van_dung_cao",
    "question": "Trong `ann_loss_and_backward`, giả sử học viên đặt reg_loss = 0.5 * l2 * (sum(W1²) + sum(W2²)) / N (chia thêm cho N) nhưng khi tính dW2 lại viết `A1 @ E2.T + l2 * W2` (không chia N). GradCheck sẽ báo lỗi thế nào?",
    "options": [
      "GradCheck vẫn PASS hoàn toàn",
      "Khi l2 > 0, `dW2` và `dW1` sẽ lớn gấp N lần thành phần đạo hàm số của L2 (còn `db1`, `db2` vẫn khớp vì bias không chịu phạt L2)",
      "Chỉ `db1` và `db2` bị lệch",
      "Cả 4 gradient đều bằng 0"
    ],
    "answer": 1,
    "explanation": "Loss và gradient phải nhất quán tuyệt đối từng hệ số: nếu phạt L2 trong loss không chia N thì dW dùng `+ l2 * W`; nếu chia N trong loss thì dW cũng phải dùng `+ (l2 / N) * W`. Bias không chịu L2 nên không bị lệch."
  },
  {
    "id": 200,
    "week": 8,
    "topic": "Tổng hợp Tuần 1 đến Tuần 8",
    "level": "van_dung_cao",
    "question": "Một tập dữ liệu gồm 3 vòng xoắn ốc đan xen nhau (Spiral 2D, 3 lớp, như bài tập Ngày 8). Trong các mô hình đã học từ Tuần 1 đến Tuần 8, mô hình nào hoàn toàn KHÔNG thể vẽ được ranh giới phân tách đạt trên 90% ngay cả khi dữ liệu không có nhiễu?",
    "options": [
      "Perceptron (PLA) hoặc Softmax Regression chạy trực tiếp trên 2 tọa độ gốc (x₁, x₂) vì cả hai chỉ tạo được ranh giới tuyến tính phẳng",
      "K-NN phân loại và ANN / MLP dùng ReLU",
      "Gaussian Naive Bayes trên tọa độ gốc so với MLP :  chỉ MLP không làm được",
      "ANN / MLP với tầng ẩn 64 nơ-ron ReLU"
    ],
    "answer": 0,
    "explanation": "PLA và Softmax Regression trên tọa độ gốc (x₁, x₂) đều chỉ chia mặt phẳng bằng đường thẳng tuyến tính, không thể cắt tách 3 nhánh xoắn ốc uốn lượn. K-NN (xét láng giềng cục bộ) và MLP 2 tầng có ReLU (gập phi tuyến) đều đạt >90% dễ dàng."
  }
);
