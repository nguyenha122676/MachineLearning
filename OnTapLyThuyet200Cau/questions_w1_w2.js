window.ML_QUIZ_BANK = window.ML_QUIZ_BANK || [];
// Tuần 1 (ID 1..25) và Tuần 2 (ID 26..50)
window.ML_QUIZ_BANK.push(
  {
    "id": 1,
    "week": 1,
    "topic": "Quy ước dữ liệu",
    "level": "nhan_biet",
    "question": "Trong quy ước ma trận chuẩn của học máy (như scikit-learn và bài thực hành Ngày 1), nếu tập huấn luyện có N mẫu và mỗi mẫu có d đặc trưng thì ma trận X và vector nhãn hồi quy y có kích thước lần lượt là gì?",
    "options": [
      "X có shape (d, N) và y có shape (d,)",
      "X có shape (N, N) và y có shape (d,)",
      "X có shape (N, d + 1) và y có shape (1, N)",
      "X có shape (N, d) và y có shape (N,)"
    ],
    "answer": 3,
    "explanation": "Mỗi hàng biểu diễn 1 mẫu dữ liệu và mỗi cột là 1 đặc trưng, nên X có N hàng, d cột tức shape (N, d), còn đầu ra hồi quy y chứa N giá trị thực tương ứng từng mẫu nên có shape (N,)."
  },
  {
    "id": 2,
    "week": 1,
    "topic": "K-NN hồi quy",
    "level": "nhan_biet",
    "question": "Vì sao thuật toán K-NN thường được xếp vào nhóm học lười (lazy learning)?",
    "options": [
      "Vì thuật toán không giải phương trình tìm trọng số lúc huấn luyện mà lưu dữ liệu lại, chỉ tính khoảng cách khi dự đoán",
      "Vì thuật toán chỉ dùng đúng 1 đặc trưng đầu vào để tính toán",
      "Vì thuật toán luôn lặp qua Gradient Descent nhiều lần rồi mới dự đoán",
      "Vì K-NN tự động xóa bớt một nửa dữ liệu huấn luyện để chạy nhanh hơn"
    ],
    "answer": 0,
    "explanation": "Khác với Linear Regression tìm sẵn vector trọng số w khi fit, K-NN gần như không tính toán gì trong bước học mà chỉ ghi nhớ tập train, đến khi có điểm truy vấn mới đo khoảng cách tới các hàng xóm."
  },
  {
    "id": 3,
    "week": 1,
    "topic": "K-NN hồi quy",
    "level": "nhan_biet",
    "question": "Với bài toán hồi quy (dự đoán một số thực liên tục), sau khi tìm được K hàng xóm gần điểm truy vấn nhất, K-NN tính giá trị dự đoán ŷ bằng cách nào?",
    "options": [
      "Lấy trung bình cộng nhãn của K hàng xóm gần nhất",
      "Lấy giá trị lớn nhất trong K nhãn hàng xóm",
      "Lấy nhãn xuất hiện nhiều lần nhất trong K hàng xóm",
      "Lấy hiệu giữa nhãn lớn nhất và nhãn nhỏ nhất"
    ],
    "answer": 0,
    "explanation": "Trong K-NN hồi quy, đầu ra là số thực nên ta lấy trung bình cộng (1/K) ∑ y_i của K hàng xóm gần nhất. Lấy nhãn theo số đông chỉ dùng cho K-NN phân loại."
  },
  {
    "id": 4,
    "week": 1,
    "topic": "Hồi quy tuyến tính",
    "level": "nhan_biet",
    "question": "Trong mô hình hồi quy tuyến tính đa biến ŷ = w₀ + w₁x₁ + ... + w_d x_d, khi chèn thêm cột toàn số 1.0 vào bên trái ma trận X để thành X_bar, cột 1.0 đó tương ứng với thành phần nào?",
    "options": [
      "Trọng số của đặc trưng cuối cùng w_d",
      "Giá trị sai số trung bình MSE",
      "Hệ số tương quan Pearson r",
      "Hệ số chặn (bias) w₀"
    ],
    "answer": 3,
    "explanation": "Khi cột đầu tiên của X_bar bằng 1, phép nhân hàng [1, x₁, ..., x_d] với vector cột [w₀, w₁, ..., w_d]ᵀ cho ra đúng w₀·1 + w₁x₁ + ... + w_d x_d, giúp gộp bias w₀ vào chung một phép nhân ma trận."
  },
  {
    "id": 5,
    "week": 1,
    "topic": "Tương quan Pearson",
    "level": "nhan_biet",
    "question": "Hệ số tương quan tuyến tính Pearson r nhận giá trị nằm trong đoạn nào?",
    "options": [
      "[-1, 1]",
      "[0, +∞)",
      "[0, 1]",
      "(-∞, +∞)"
    ],
    "answer": 0,
    "explanation": "Do bất đẳng thức Cauchy-Schwarz, hệ số tương quan r luôn nằm trong [-1, 1]: r = +1 khi tương quan thuận hoàn hảo, r = -1 khi tương quan nghịch hoàn hảo và r ≈ 0 khi không có liên hệ tuyến tính."
  },
  {
    "id": 6,
    "week": 1,
    "topic": "Độ đo hồi quy",
    "level": "nhan_biet",
    "question": "Công thức nào sau đây tính đúng hệ số xác định R² với e_i = y_i - ŷ_i và ȳ là trung bình cộng của y?",
    "options": [
      "R² = 1 - [∑(y_i - ŷ_i)²] / [∑(y_i - ȳ)²]",
      "R² = [∑(y_i - ŷ_i)²] / [∑(y_i - ȳ)²]",
      "R² = 1 - [∑|y_i - ŷ_i|] / N",
      "R² = √(MSE)"
    ],
    "answer": 0,
    "explanation": "R² = 1 - SS_res / SS_tot, đo xem mô hình giảm được bao nhiêu phần trăm tổng bình phương sai số so với cách đoán ngây thơ luôn lấy giá trị trung bình ȳ."
  },
  {
    "id": 7,
    "week": 1,
    "topic": "Hồi quy tuyến tính",
    "level": "nhan_biet",
    "question": "Phương trình chuẩn (Normal Equation) để tìm nghiệm bình phương tối thiểu OLS của hồi quy tuyến tính đa biến có dạng nào?",
    "options": [
      "X_bar · w = y",
      "X_barᵀ w = y",
      "(X_barᵀ X_bar) w = X_barᵀ y",
      "(X_bar X_barᵀ) w = y"
    ],
    "answer": 2,
    "explanation": "Lấy đạo hàm của RSS(w) = ||X_bar w - y||₂² theo w rồi đặt bằng 0 thu được 2 X_barᵀ (X_bar w - y) = 0, suy ra phương trình chuẩn (X_barᵀ X_bar) w = X_barᵀ y."
  },
  {
    "id": 8,
    "week": 1,
    "topic": "K-NN hồi quy",
    "level": "thong_hieu",
    "question": "Vì sao K-NN hồi quy không bao giờ dự đoán được một giá trị nằm ngoài khoảng [min(y_train), max(y_train)] (không ngoại suy được)?",
    "options": [
      "Vì kết quả dự đoán là trung bình cộng của K nhãn thật trong tập train nên luôn nằm giữa giá trị nhỏ nhất và lớn nhất của tập train",
      "Vì K-NN tự động cắt giá trị đầu ra bằng hàm sigmoid",
      "Vì ma trận khoảng cách luôn được chuẩn hóa về đoạn [0, 1]",
      "Vì giả nghịch đảo pinv chặn giá trị ngoại suy"
    ],
    "answer": 0,
    "explanation": "Trung bình cộng của bất kỳ K phần tử nào lấy từ tập y_train luôn lớn hơn hoặc bằng min(y_train) và nhỏ hơn hoặc bằng max(y_train). Do đó dù điểm mới nằm rất xa (ví dụ x = 1000), K-NN vẫn chỉ lặp lại trung bình của nhóm điểm rìa."
  },
  {
    "id": 9,
    "week": 1,
    "topic": "Hồi quy tuyến tính",
    "level": "thong_hieu",
    "question": "Khi cài đặt OLS trong NumPy, vì sao bài thực hành bắt buộc dùng np.linalg.pinv(X_barᵀ @ X_bar) thay cho np.linalg.inv(X_barᵀ @ X_bar)?",
    "options": [
      "Vì pinv luôn trả về kết quả nhanh gấp 100 lần inv trên mọi dữ liệu",
      "Vì khi hai cột đặc trưng tỷ lệ tuyến tính với nhau (đa cộng tuyến), X_barᵀ X_bar bị suy biến (det = 0) khiến inv báo lỗi Singular matrix còn pinv vẫn giải được",
      "Vì inv chỉ chạy được khi có đúng 1 biến đầu vào",
      "Vì inv trả về số phức còn pinv trả về số nguyên"
    ],
    "answer": 1,
    "explanation": "Nếu một cột đặc trưng là bội số hoặc tổ hợp tuyến tính của cột khác (ví dụ cột 2 = 2 × cột 1), ma trận X_barᵀ X_bar không đủ hạng nên không khả nghịch. Giả nghịch đảo Moore-Penrose (pinv) xử lý an toàn trường hợp suy biến này."
  },
  {
    "id": 10,
    "week": 1,
    "topic": "K-NN hồi quy",
    "level": "thong_hieu",
    "question": "Trong bài toán dự đoán giá nhà có cột diện tích (50 đến 250 m²) và cột số phòng ngủ (1 đến 5 phòng), nếu không chuẩn hóa thang đo thì mô hình nào bị lệch nặng hơn?",
    "options": [
      "Linear Regression OLS vì không thể nhân ma trận hai cột khác đơn vị",
      "Cả hai đều cho kết quả sai như nhau và không thể dự đoán",
      "K-NN vì khoảng cách Euclid cộng bình phương độ lệch trực tiếp nên cột diện tích hàng trăm mét vuông lấn át hoàn toàn chênh lệch vài phòng ngủ",
      "Không mô hình nào bị ảnh hưởng"
    ],
    "answer": 2,
    "explanation": "Khoảng cách Euclid tính √(Δx₁² + Δx₂²), nên chênh lệch 50 m² (50² = 2500) đè bẹp chênh lệch 2 phòng ngủ (2² = 4). Trong khi đó OLS tự co giãn hệ số w₁, w₂ theo đơn vị nên đường thẳng dự đoán vẫn giữ nguyên."
  },
  {
    "id": 11,
    "week": 1,
    "topic": "Độ đo hồi quy",
    "level": "thong_hieu",
    "question": "Một tập dữ liệu bất động sản có một căn biệt thự bị nhập nhầm giá cao gấp 10 lần bình thường. Độ đo sai số nào bị ngoại lai này kéo tăng vọt mạnh nhất?",
    "options": [
      "MAE vì lấy trị tuyệt đối làm sai số lớn thêm",
      "MSE vì sai số ở điểm ngoại lai bị bình phương lên (10² = 100 lần)",
      "Số mẫu N",
      "Tất cả các độ đo bị kéo như nhau"
    ],
    "answer": 1,
    "explanation": "MSE = (1/N) ∑(y_i - ŷ_i)² bình phương sai số nên một điểm lệch lớn gấp 10 lần sẽ đóng góp mức phạt lớn gấp 100 lần vào tổng lỗi, nhạy cảm với ngoại lai hơn nhiều so với MAE."
  },
  {
    "id": 12,
    "week": 1,
    "topic": "Độ đo hồi quy",
    "level": "thong_hieu",
    "question": "Khi đánh giá một mô hình hồi quy trên tập kiểm thử thu được R² < 0 (ví dụ R² = -0.35), điều đó có ý nghĩa gì?",
    "options": [
      "Mô hình dự đoán còn tệ hơn cả cách đoán ngây thơ luôn lấy giá trị trung bình ȳ của tập đang xét",
      "Code tính sai vì R² không bao giờ âm được",
      "Mô hình học sai dấu nên cần nhân kết quả dự đoán với -1",
      "Các biến đầu vào có tương quan thuận với nhau"
    ],
    "answer": 0,
    "explanation": "Theo công thức R² = 1 - SS_res / SS_tot, khi SS_res > SS_tot thì R² âm. Nghĩa là sai số của mô hình thậm chí còn lớn hơn sai số khi nhắm mắt đoán mọi điểm đều bằng mức trung bình ȳ."
  },
  {
    "id": 13,
    "week": 1,
    "topic": "Lập trình NumPy Tuần 1",
    "level": "thong_hieu",
    "question": "Khi viết hàm euclidean_distances(X_train, x_query) với X_train shape (N, d) và x_query shape (d,), vì sao trong NumPy cần reshape x_query thành (1, -1) rồi gọi np.linalg.norm(X_arr - q_arr, axis=1)?",
    "options": [
      "Để broadcast phép trừ tới tất cả N hàng của X_arr và lấy chuẩn L₂ dọc theo từng hàng (chiều đặc trưng) ra mảng (N,)",
      "Để cộng thêm cột bias 1.0 vào x_query",
      "Để tính trung bình của d đặc trưng",
      "Vì np.linalg.norm mặc định chỉ nhận mảng 3 chiều"
    ],
    "answer": 0,
    "explanation": "X_arr có shape (N, d) trừ q_arr shape (1, d) tạo ma trận hiệu (N, d). Gọi norm(..., axis=1) tính độ dài vector sai lệch cho từng trong N hàng, trả về đúng N khoảng cách dạng (N,)."
  },
  {
    "id": 14,
    "week": 1,
    "topic": "Hồi quy tuyến tính",
    "level": "thong_hieu",
    "question": "Với mô hình OLS có hệ số chặn w₀, trên chính tập huấn luyện, giá trị trung bình (kỳ vọng mẫu) của các phần dư e_i = y_i - ŷ_i bằng bao nhiêu?",
    "options": [
      "Xấp xỉ 0 (bằng 0 về mặt giải tích)",
      "Luôn bằng 1.0",
      "Bằng chính phương sai của y",
      "Bằng w₀"
    ],
    "answer": 0,
    "explanation": "Từ phương trình chuẩn X_barᵀ (y - X_bar w) = 0, hàng đầu tiên của X_barᵀ toàn số 1 nên tích vô hướng với vector phần dư e cho ∑ e_i = 0, tức trung bình phần dư ē = 0."
  },
  {
    "id": 15,
    "week": 1,
    "topic": "K-NN hồi quy",
    "level": "thong_hieu",
    "question": "Trong bài thực hành SAT_GPA.csv dùng K-NN hồi quy, nếu chọn K quá nhỏ (như K = 1) so với K vừa phải (như K = 8), điều gì thường xảy ra?",
    "options": [
      "K = 1 cho đường dự đoán rất mượt và bỏ qua nhiễu",
      "K càng lớn mô hình càng khớp sát mọi điểm nhiễu trong tập train",
      "K = 1 luôn cho sai số trên tập test thấp nhất mọi lúc",
      "K = 1 nhạy cảm mạnh với điểm nhiễu cá biệt gần nhất (dễ overfitting), còn K lớn hơn giúp lấy trung bình ổn định hơn"
    ],
    "answer": 3,
    "explanation": "Khi K = 1, dự đoán tại x_q sao chép nguyên nhãn của đúng 1 hàng xóm gần nhất nên chỉ cần hàng xóm đó bị nhiễu là kết quả lệch theo; tăng K (vừa phải) làm mượt nhiễu nhờ lấy trung bình nhiều điểm."
  },
  {
    "id": 16,
    "week": 1,
    "topic": "Khoảng cách Euclid",
    "level": "van_dung_thap",
    "question": "Khoảng cách Euclid giữa điểm A = (1, 2) và điểm B = (4, 6) bằng bao nhiêu?",
    "options": [
      "3.0",
      "7.0",
      "5.0",
      "25.0"
    ],
    "answer": 2,
    "explanation": "d(A, B) = √((4 - 1)² + (6 - 2)²) = √(3² + 4²) = √(9 + 16) = √25 = 5.0."
  },
  {
    "id": 17,
    "week": 1,
    "topic": "K-NN hồi quy",
    "level": "van_dung_thap",
    "question": "Cho 3 điểm huấn luyện 1 chiều: (x=1, y=10), (x=2, y=20), (x=10, y=50). Với K = 2, dự đoán của K-NN hồi quy tại x_q = 1.6 là bao nhiêu?",
    "options": [
      "35.0",
      "26.67",
      "30.0",
      "15.0"
    ],
    "answer": 3,
    "explanation": "Khoảng cách từ x_q = 1.6 tới 3 điểm là |1 - 1.6| = 0.6, |2 - 1.6| = 0.4, |10 - 1.6| = 8.4. Hai hàng xóm gần nhất là x=2 (y=20) và x=1 (y=10), trung bình là (20 + 10) / 2 = 15.0."
  },
  {
    "id": 18,
    "week": 1,
    "topic": "Hồi quy tuyến tính 1 biến",
    "level": "van_dung_thap",
    "question": "Cho 3 điểm (1, 3), (2, 5), (3, 7). Áp dụng OLS 1 biến ŷ = w₀ + w₁x, giá trị (w₀, w₁) và dự đoán tại x = 4 lần lượt là bao nhiêu?",
    "options": [
      "w₀ = 0, w₁ = 2.5, ŷ(4) = 10.0",
      "w₀ = 1.0, w₁ = 2.0, ŷ(4) = 9.0",
      "w₀ = 2.0, w₁ = 1.0, ŷ(4) = 6.0",
      "w₀ = 1.0, w₁ = 3.0, ŷ(4) = 13.0"
    ],
    "answer": 1,
    "explanation": "Ta có x̄ = 2, ȳ = 5. w₁ = [(-1)(-2) + 0·0 + 1·2] / [(-1)² + 0 + 1²] = 4/2 = 2.0; w₀ = 5 - 2×2 = 1.0. Thay x = 4 cho ŷ = 1 + 2×4 = 9.0."
  },
  {
    "id": 19,
    "week": 1,
    "topic": "Độ đo hồi quy",
    "level": "van_dung_thap",
    "question": "Cho y_true = [2, 4, 6] và y_pred = [2, 2, 8]. Giá trị RSS, MAE và R² lần lượt là bao nhiêu?",
    "options": [
      "RSS = 4, MAE = 2.0, R² = 0.5",
      "RSS = 0, MAE = 0.0, R² = 1.0",
      "RSS = 8, MAE = 2.0, R² = 1.0",
      "RSS = 8, MAE = 4/3, R² = 0.0"
    ],
    "answer": 3,
    "explanation": "Sai số từng điểm là 0, 2, -2. Do đó RSS = 0² + 2² + (-2)² = 8, MAE = (0 + 2 + 2)/3 = 4/3. Trung bình ȳ = 4 nên SS_tot = (2-4)² + 0 + (6-4)² = 8, suy ra R² = 1 - 8/8 = 0.0."
  },
  {
    "id": 20,
    "week": 1,
    "topic": "Độ đo hồi quy",
    "level": "van_dung_thap",
    "question": "Với y_true = [10, 20, 30] và y_pred = [10, 22, 28], hệ số R² bằng bao nhiêu?",
    "options": [
      "0.80",
      "0.92",
      "1.00",
      "0.96"
    ],
    "answer": 3,
    "explanation": "RSS = 0² + (-2)² + 2² = 8. Trung bình ȳ = 20 nên SS_tot = (-10)² + 0 + 10² = 200. Vậy R² = 1 - 8/200 = 1 - 0.04 = 0.96."
  },
  {
    "id": 21,
    "week": 1,
    "topic": "Tương quan Pearson",
    "level": "van_dung_thap",
    "question": "Với hai chuỗi x = [1, 2, 3] và y = [5, 3, 1], hệ số tương quan Pearson r bằng bao nhiêu?",
    "options": [
      "+1.0",
      "-1.0",
      "-0.5",
      "0.0"
    ],
    "answer": 1,
    "explanation": "Khi x tăng đều 1 đơn vị thì y giảm đều 2 đơn vị theo đúng đường thẳng y = 7 - 2x có độ dốc âm, nên tương quan nghịch hoàn hảo r = -1.0."
  },
  {
    "id": 22,
    "week": 1,
    "topic": "Hồi quy tuyến tính đa biến",
    "level": "van_dung_cao",
    "question": "Một mô hình Linear Regression có vector trọng số w = [2.0, 3.0, -1.0] (trong đó w₀ = 2.0 là bias). Dự đoán ŷ cho ma trận X = [[1, 2], [0, 4]] là vector nào?",
    "options": [
      "[3.0, -2.0]",
      "[5.0, -4.0]",
      "[1.0, -4.0]",
      "[7.0, 2.0]"
    ],
    "answer": 0,
    "explanation": "Sau khi thêm cột 1 vào bên trái, X_bar = [[1, 1, 2], [1, 0, 4]]. Nhân X_bar @ w cho mẫu 1: 2 + 3(1) - 1(2) = 3.0; mẫu 2: 2 + 3(0) - 1(4) = -2.0."
  },
  {
    "id": 23,
    "week": 1,
    "topic": "Độ đo hồi quy (biên)",
    "level": "van_dung_cao",
    "question": "Trong bộ test regression_metrics, nếu toàn bộ giá trị thật đều bằng nhau y_true = [5, 5, 5] còn mô hình dự đoán y_pred = [4, 5, 6] (SS_tot = 0, RSS = 2), quy ước trả về R² bằng bao nhiêu?",
    "options": [
      "0.0",
      "1.0",
      "-2.0",
      "NaN"
    ],
    "answer": 0,
    "explanation": "Khi SS_tot == 0 (y_true không biến thiên), phép chia rss / ss_tot gây chia cho 0. Quy ước an toàn trong bài tập trả về 1.0 nếu rss == 0 (đoán trúng hết) và trả về 0.0 nếu rss > 0."
  },
  {
    "id": 24,
    "week": 1,
    "topic": "Hồi quy tuyến tính 1 biến",
    "level": "van_dung_cao",
    "question": "Cho 3 điểm (0, 2), (2, 2), (4, 8). Hãy tính nghiệm OLS 1 biến (w₀, w₁) và kiểm tra tổng 3 phần dư ∑ e_i trên 3 điểm này.",
    "options": [
      "w₀ = 1.0, w₁ = 1.5, ∑ e_i = 0.0",
      "w₀ = 2.0, w₁ = 1.5, ∑ e_i = -3.0",
      "w₀ = 1.0, w₁ = 2.0, ∑ e_i = -1.0",
      "w₀ = 0.0, w₁ = 2.0, ∑ e_i = 0.0"
    ],
    "answer": 0,
    "explanation": "x̄ = 2, ȳ = 4. Tử w₁ = (-2)(-2) + 0 + (2)(4) = 12; mẫu w₁ = (-2)² + 0 + 2² = 8 nên w₁ = 1.5, suy ra w₀ = 4 - 1.5×2 = 1.0. Các giá trị đoán là [1, 4, 7], phần dư [1, -2, 1] có tổng đúng bằng 0."
  },
  {
    "id": 25,
    "week": 1,
    "topic": "K-NN vs OLS",
    "level": "van_dung_cao",
    "question": "Trên tập train gồm 3 điểm (1, 2), (2, 4), (3, 8), khi truy vấn tại x_q = 10, sự khác biệt đầu ra giữa K-NN (k = 2) và OLS 1 biến (w₀ = -1.333, w₁ = 3.0) là gì?",
    "options": [
      "K-NN ra 6.0 (trung bình hai điểm gần nhất 4 và 8), còn OLS ngoại suy tuyến tính ra ≈ 28.67",
      "Cả hai đều ra khoảng 28.67 vì x_q = 10 nằm theo xu hướng tăng",
      "K-NN ra 10.0 còn OLS ra 8.0",
      "K-NN báo lỗi ValueError vì x_q > 3"
    ],
    "answer": 0,
    "explanation": "Tại x_q = 10, hai điểm train gần nhất vẫn là (2, 4) và (3, 8), nên K-NN (k=2) trả về (4 + 8)/2 = 6.0 (không ngoại suy). Còn OLS kéo dài đường thẳng ŷ = -1.333 + 3×10 ≈ 28.67."
  },
  {
    "id": 26,
    "week": 2,
    "topic": "Định lý Bayes",
    "level": "nhan_biet",
    "question": "Trong Định lý Bayes P(y = c | x) = P(y = c) · P(x | y = c) / P(x), đại lượng P(y = c) được gọi là gì?",
    "options": [
      "Prior (xác suất tiên nghiệm)",
      "Likelihood (độ hợp lý)",
      "Posterior (xác suất hậu nghiệm)",
      "Evidence (bằng chứng)"
    ],
    "answer": 0,
    "explanation": "P(y = c) là xác suất tiên nghiệm (Prior), phản ánh tỷ lệ xuất hiện của lớp c trong tập huấn luyện (N_c / N) trước khi quan sát đặc trưng x."
  },
  {
    "id": 27,
    "week": 2,
    "topic": "Giả thiết Naive Bayes",
    "level": "nhan_biet",
    "question": "Từ \"Naive\" (ngây thơ) trong thuật toán Naive Bayes xuất phát từ giả thiết nào?",
    "options": [
      "Các đặc trưng x₁, x₂, ..., x_d độc lập có điều kiện với nhau khi đã biết nhãn lớp y = c",
      "Mọi lớp đều có số lượng mẫu bằng nhau",
      "Mọi đặc trưng phải là số nguyên không âm",
      "Ranh giới phân tách luôn là một đường tròn"
    ],
    "answer": 0,
    "explanation": "Nhờ giả thiết độc lập có điều kiện khi biết lớp y = c, xác suất đồng thời P(x₁, ..., x_d | c) được tách gọn thành tích từng đặc trưng ∏ P(x_j | c)."
  },
  {
    "id": 28,
    "week": 2,
    "topic": "Biến thể Naive Bayes",
    "level": "nhan_biet",
    "question": "Biến thể Naive Bayes nào phù hợp nhất với dữ liệu đo lường số thực liên tục như chiều dài/rộng cánh hoa trong bộ iris.csv?",
    "options": [
      "Gaussian Naive Bayes",
      "Multinomial Naive Bayes",
      "Bernoulli Naive Bayes",
      "Categorical Naive Bayes chỉ nhận nhị phân"
    ],
    "answer": 0,
    "explanation": "Gaussian Naive Bayes giả sử mỗi đặc trưng liên tục trong một lớp tuân theo phân phối chuẩn N(μ_cj, σ_cj²), tham số học trực tiếp là trung bình và phương sai."
  },
  {
    "id": 29,
    "week": 2,
    "topic": "Biến thể Naive Bayes",
    "level": "nhan_biet",
    "question": "Khi dữ liệu gồm các cột chỉ ghi nhận có (1) hoặc không (0), ví dụ 30 cột triệu chứng bệnh nhân, ta dùng biến thể Naive Bayes nào?",
    "options": [
      "Gaussian Naive Bayes",
      "Bernoulli Naive Bayes",
      "Linear Regression",
      "Multiclass Softmax"
    ],
    "answer": 1,
    "explanation": "Bernoulli Naive Bayes thiết kế cho đặc trưng nhị phân {0, 1}, mô hình hóa xác suất có mặt p_cj và vắng mặt (1 - p_cj) của từng đặc trưng."
  },
  {
    "id": 30,
    "week": 2,
    "topic": "Confusion Matrix",
    "level": "nhan_biet",
    "question": "Trong ma trận nhầm lẫn nhị phân chuẩn 2×2 sắp theo thứ tự [âm, dương]: [[TN, FP], [FN, TP]], phần tử FP (False Positive) đại diện cho điều gì?",
    "options": [
      "Mẫu thật dương và mô hình đoán đúng là dương",
      "Mẫu thật âm và mô hình đoán đúng là âm",
      "Mẫu thật dương nhưng mô hình đoán nhầm thành âm",
      "Mẫu thật âm nhưng mô hình đoán nhầm thành dương"
    ],
    "answer": 3,
    "explanation": "FP (báo động giả) là ca thực tế thuộc lớp âm nhưng bị dự đoán nhầm sang lớp dương, nằm ở hàng âm (hàng 0), cột dương (cột 1)."
  },
  {
    "id": 31,
    "week": 2,
    "topic": "Độ đo phân loại",
    "level": "nhan_biet",
    "question": "Công thức nào biểu diễn đúng Precision và Recall của lớp dương?",
    "options": [
      "Precision = TP / (TP + FN) và Recall = TP / (TP + FP)",
      "Precision = (TP + TN) / N và Recall = TP / TN",
      "Precision = TP / (TP + FP) và Recall = TP / (TP + FN)",
      "Precision = FP / (TP + FP) và Recall = FN / (TP + FN)"
    ],
    "answer": 2,
    "explanation": "Precision đo độ chuẩn trong số các ca máy báo dương: TP / (TP + FP). Recall đo tỷ lệ tìm ra đúng trong tổng số ca dương thật: TP / (TP + FN)."
  },
  {
    "id": 32,
    "week": 2,
    "topic": "Biến thể Naive Bayes",
    "level": "nhan_biet",
    "question": "Công thức log-PDF của phân phối chuẩn Gauss được viết bằng NumPy thuần trong predict_gaussian_nb có dạng nào?",
    "options": [
      "-0.5 * np.log(2 * np.pi * var) - ((x - mean) ** 2) / (2 * var)",
      "np.exp((x - mean) ** 2 / var)",
      "x * np.log(mean) + (1 - x) * np.log(var)",
      "np.sum((x - mean) ** 2)"
    ],
    "answer": 0,
    "explanation": "Lấy logarit tự nhiên hai vế hàm mật độ chuẩn (1 / √(2πσ²)) · exp(-(x - μ)² / (2σ²)) thu được chính xác -0.5 ln(2πσ²) - (x - μ)² / (2σ²)."
  },
  {
    "id": 33,
    "week": 2,
    "topic": "Quy tắc MAP & Log-trick",
    "level": "thong_hieu",
    "question": "Vì sao khi cài đặt Naive Bayes trên máy tính ta luôn cộng các ln P(x_j | c) thay vì nhân trực tiếp các P(x_j | c)?",
    "options": [
      "Vì phép cộng luôn cho xác suất hậu nghiệm lớn hơn 1",
      "Vì mẫu số P(x) chỉ triệt tiêu sau khi lấy ln",
      "Vì hàm ln chỉ nhận giá trị dương",
      "Vì nhân nhiều số nhỏ hơn 1 liên tiếp (như 1000 từ trong văn bản) sẽ bị tràn số dưới (underflow) về 0.0, còn lấy ln biến tích thành tổng giúp giữ ổn định số học mà vẫn bảo toàn thứ tự cực đại"
    ],
    "answer": 3,
    "explanation": "Hàm ln là hàm đồng biến nên lớp có tích lớn nhất cũng chính là lớp có tổng logarit lớn nhất. Chuyển tích sang tổng tránh hoàn toàn hiện tượng tích tiến sát 0.0 thành 0 trên số thực 64-bit."
  },
  {
    "id": 34,
    "week": 2,
    "topic": "Laplace Smoothing",
    "level": "thong_hieu",
    "question": "Nếu một từ trong câu kiểm thử chưa từng xuất hiện trong tập huấn luyện của lớp c mà không dùng làm trơn Laplace (α = 0), chuyện gì xảy ra khi tính xác suất lớp c?",
    "options": [
      "Từ đó có P(x_j | c) = 0 (hoặc ln(0) = -∞), kéo toàn bộ điểm số của lớp c sụp đổ dù các từ còn lại ủng hộ lớp c rất mạnh",
      "Từ đó tự động được gán xác suất 0.5",
      "Mô hình tự động xóa toàn bộ cột của từ đó khỏi tập train",
      "Kết quả không bị ảnh hưởng"
    ],
    "answer": 0,
    "explanation": "Chỉ một thừa số bằng 0 làm cả tích xác suất bằng 0. Cộng α > 0 ở tử (và cộng tương ứng ở mẫu) giữ mọi xác suất đều dương, đóng vai trò như một phiếu giữ chỗ cho sự kiện hiếm."
  },
  {
    "id": 35,
    "week": 2,
    "topic": "Bernoulli vs Multinomial NB",
    "level": "thong_hieu",
    "question": "Khi phân loại cùng một văn bản có từ xuất hiện 0 lần và từ xuất hiện 3 lần, Bernoulli NB và Multinomial NB xử lý khác nhau ở điểm nào?",
    "options": [
      "Cả hai đều chỉ quan tâm từ xuất hiện ít nhất 1 lần và bỏ qua từ vắng mặt",
      "Multinomial NB phạt sự vắng mặt của từ còn Bernoulli thì không",
      "Bernoulli NB quy ước mọi từ có mặt thành 1 (không phân biệt lặp 1 hay 3 lần) và phạt cả các từ vắng mặt bằng ln(1 - p_cj); Multinomial NB đếm đúng số lần lặp 3 nhưng bỏ qua các từ vắng mặt (0 · ln p = 0)",
      "Bernoulli NB cộng tổng lượt từ làm mẫu số còn Multinomial dùng N_c"
    ],
    "answer": 2,
    "explanation": "Bernoulli NB dùng x_j ∈ {0, 1} nên từ lặp 3 lần chỉ tính là có (1), còn từ bằng 0 góp ln(1 - p_cj). Multinomial NB nhân số lần x_j vào ln(p_cj) nên x_j = 0 tự triệt tiêu."
  },
  {
    "id": 36,
    "week": 2,
    "topic": "Dữ liệu bảng & Multinomial NB",
    "level": "thong_hieu",
    "question": "Trên dữ liệu bảng nhiều lựa chọn như multinomial_nb_orders.csv (cột thành phố, thiết bị), vì sao KHÔNG nên dùng LabelEncoder gán mã 0, 1, ..., 19 rồi đưa thẳng vào MultinomialNB?",
    "options": [
      "Vì MultinomialNB sẽ hiểu nhầm mã danh mục (ví dụ Hà Nội = 0, TP.HCM = 19) là số lần lặp lại và xem thành phố 19 mang trọng số gấp 19 lần thành phố 1",
      "Vì MultinomialNB chỉ chấp nhận chuỗi chữ không nhận số",
      "Vì LabelEncoder làm mất thứ tự ngày tháng",
      "Vì số 0 làm lỗi chia cho 0"
    ],
    "answer": 0,
    "explanation": "Multinomial NB xem giá trị cột là tần suất đếm. Mã hóa thành phố bằng 0..19 tạo ra quan hệ thứ tự và tần suất giả tạo; cách đúng là One-Hot Encoding hoặc tính trực tiếp phân số (count + α)/(N_k + M_i·α)."
  },
  {
    "id": 37,
    "week": 2,
    "topic": "Gaussian NB",
    "level": "thong_hieu",
    "question": "Vì sao Gaussian Naive Bayes ít phụ thuộc vào việc chuẩn hóa thang đo (như đổi từ mét sang centimet) hơn K-NN?",
    "options": [
      "Vì Gaussian NB tự động chạy PCA bên trong",
      "Vì Gaussian NB chỉ chọn cột có giá trị lớn nhất",
      "Vì Gaussian NB dùng chuẩn L₁",
      "Vì Gaussian NB không dùng khoảng cách giữa các điểm mà tính riêng mật độ chuẩn của từng cột j bằng (x_j - μ_cj)² / (2σ_cj²)"
    ],
    "answer": 3,
    "explanation": "Khi nhân cột j lên 100 lần, cả (x_j - μ_cj) lẫn σ_cj đều tăng 100 lần nên tỷ số (x_j - μ_cj)² / σ_cj² bất biến; phần log(σ_cj) chỉ cộng cùng một hằng số vào mọi lớp nên không đổi lớp chiến thắng."
  },
  {
    "id": 38,
    "week": 2,
    "topic": "Precision vs Recall",
    "level": "thong_hieu",
    "question": "Trong bài toán sàng lọc bệnh nhân ung thư vú (lớp 4 ác tính) và lọc email rác (lớp Spam), cặp ưu tiên nào hợp lý hơn trong thực tế?",
    "options": [
      "Sàng lọc ung thư ưu tiên Precision; lọc Spam ưu tiên Recall",
      "Cả hai đều ưu tiên cho Precision bằng 0",
      "Cả hai đều chỉ cần tối đa Accuracy",
      "Sàng lọc ung thư ưu tiên Recall (tránh bỏ sót ca bệnh thật); lọc Spam ưu tiên Precision (tránh nhét nhầm thư quan trọng vào Spam)"
    ],
    "answer": 3,
    "explanation": "Bỏ sót bệnh nhân ung thư (FN cao, Recall thấp) gây nguy hiểm tính mạng, nên cần Recall cao rồi xét nghiệm lại. Còn với Spam, nhét nhầm email học bổng/công việc vào Spam (FP cao, Precision thấp) rất tai hại."
  },
  {
    "id": 39,
    "week": 2,
    "topic": "Gaussian NB",
    "level": "thong_hieu",
    "question": "Trong hàm fit_gaussian_nb, vì sao cần cộng thêm eps = 1e-9 vào phương sai np.var(X_c, axis=0)?",
    "options": [
      "Để ép giá trị trung bình bằng 0",
      "Để biến phân phối chuẩn thành phân phối Bernoulli",
      "Để tránh lỗi chia cho 0 hoặc log(0) khi một cột trong lớp c có mọi mẫu bằng nhau (phương sai bằng 0)",
      "Để tăng số chiều dữ liệu"
    ],
    "answer": 2,
    "explanation": "Nếu toàn bộ mẫu của lớp c có cùng giá trị ở cột j, np.var trả về 0.0, khiến phép chia cho 2*vars_ và np.log(2*pi*vars_) phát sinh Inf/NaN. Cộng eps nhỏ tránh sập tính toán."
  },
  {
    "id": 40,
    "week": 2,
    "topic": "Bẫy cài đặt Naive Bayes",
    "level": "thong_hieu",
    "question": "Trên tập dữ liệu iris.csv có nhãn chữ ('Setosa', 'Versicolor', 'Virginica'), nếu ở cuối hàm predict_gaussian_nb ta trả về thẳng np.argmax(scores) thay vì classes[np.argmax(scores)], lỗi gì xảy ra?",
    "options": [
      "Hàm trả về mảng kiểu float64",
      "Hàm vẫn đúng hoàn toàn",
      "Hàm chạy nhanh hơn và tăng độ chính xác",
      "Hàm sẽ trả về số nguyên 0, 1, 2 thay vì nhãn chữ gốc 'Setosa', 'Versicolor', 'Virginica' nên so sánh yp == y_test sai hết"
    ],
    "answer": 3,
    "explanation": "np.argmax trả về vị trí chỉ số (0, 1, 2), không phải tên nhãn thật của bài toán (chữ hoặc mã như [2, 4]). Luôn phải tra ngược qua model['classes'][idx]."
  },
  {
    "id": 41,
    "week": 2,
    "topic": "Bernoulli NB",
    "level": "van_dung_thap",
    "question": "Với Bernoulli Naive Bayes (α = 1.0), lớp B có N_B = 3 văn bản, trong đó từ \"Hà-Nội\" xuất hiện ở 2 văn bản (x₁ = 1). Xác suất p_{B,1} sau làm trơn là bao nhiêu?",
    "options": [
      "2 / 3 = 0.667",
      "(2 + 1) / (3 + 9) = 0.25",
      "(2 + 1) / (3 + 2) = 0.60",
      "(3 + 1) / (11 + 9) = 0.20"
    ],
    "answer": 2,
    "explanation": "Công thức Bernoulli có 2 khả năng giá trị (0 và 1) nên mẫu số là N_c + 2α = 3 + 2×1 = 5. Tử số là 2 + 1 = 3, cho p = 3/5 = 0.60."
  },
  {
    "id": 42,
    "week": 2,
    "topic": "Multinomial Text NB",
    "level": "van_dung_thap",
    "question": "Với bài văn bản Bắc-Nam dùng Multinomial NB (α = 1.0, từ điển d = 9 từ), lớp B có 3 câu tổng cộng 11 lượt từ xuất hiện, riêng từ \"Hà-Nội\" lặp tổng cộng 3 lần. Xác suất P(\"Hà-Nội\" | B) là bao nhiêu?",
    "options": [
      "(3 + 1) / (11 + 9) = 4 / 20 = 0.20",
      "(3 + 1) / (11 + 2) = 4 / 13",
      "3 / 11",
      "(3 + 1) / (3 + 9) = 4 / 12"
    ],
    "answer": 0,
    "explanation": "Mẫu số của Multinomial text NB là tổng số lượt từ trong toàn lớp c cộng α·d = 11 + 1×9 = 20. Tử số là 3 + 1 = 4, vậy xác suất là 4/20 = 0.20."
  },
  {
    "id": 43,
    "week": 2,
    "topic": "Categorical NB Laplace",
    "level": "van_dung_thap",
    "question": "Trong lớp k có 5 đơn hàng với cột thiết bị là [\"ios\", \"web\", \"ios\", \"ios\", \"android\"]. Biết cột thiết bị có M = 5 loại tất cả, dùng α = 1.0, xác suất gặp thiết bị chưa xuất hiện \"windows\" ở lớp k là bao nhiêu?",
    "options": [
      "0.0",
      "(0 + 1) / (5 + 5×1) = 0.10",
      "1 / (5 + 2) = 1 / 7",
      "(0 + 1) / (5 + 1) = 1 / 6"
    ],
    "answer": 1,
    "explanation": "Theo công thức categorical_laplace_prob: (count + α) / (N_k + M·α) = (0 + 1) / (5 + 5×1) = 1/10 = 0.10."
  },
  {
    "id": 44,
    "week": 2,
    "topic": "Độ đo phân loại nhị phân",
    "level": "van_dung_thap",
    "question": "Cho y_true = [1, 1, 0, 0] và y_pred = [1, 0, 1, 0] với pos_label = 1. Giá trị Accuracy, Precision, Recall, F₁ lần lượt là bao nhiêu?",
    "options": [
      "Accuracy = 0.5, Precision = 0.0, Recall = 0.5, F₁ = 0.0",
      "Accuracy = 0.5, Precision = 1.0, Recall = 0.5, F₁ = 0.67",
      "Accuracy = 0.75, Precision = 0.5, Recall = 0.5, F₁ = 0.5",
      "Đều bằng 0.5"
    ],
    "answer": 3,
    "explanation": "TP = 1, FN = 1, FP = 1, TN = 1. Do đó Accuracy = 2/4 = 0.5, Precision = 1/2 = 0.5, Recall = 1/2 = 0.5, F₁ = 2×0.5×0.5 / (0.5 + 0.5) = 0.5."
  },
  {
    "id": 45,
    "week": 2,
    "topic": "Độ đo phân loại nhị phân",
    "level": "van_dung_thap",
    "question": "Một mô hình chẩn đoán có TP = 2, FP = 2, FN = 0, TN = 6. Giá trị Precision, Recall và F₁ của mô hình là bao nhiêu?",
    "options": [
      "Precision = 0.5, Recall = 1.0, F₁ = 2/3",
      "Precision = 1.0, Recall = 0.5, F₁ = 2/3",
      "Precision = 0.5, Recall = 0.5, F₁ = 0.5",
      "Precision = 0.8, Recall = 1.0, F₁ = 0.89"
    ],
    "answer": 0,
    "explanation": "Precision = 2 / (2 + 2) = 0.5; Recall = 2 / (2 + 0) = 1.0; F₁ = 2 × 0.5 × 1.0 / (0.5 + 1.0) = 1.0 / 1.5 = 2/3 ≈ 0.667."
  },
  {
    "id": 46,
    "week": 2,
    "topic": "Gaussian NB",
    "level": "van_dung_thap",
    "question": "Cho lớp A gồm 2 mẫu [[2.0, 5.0], [4.0, 5.0]] và eps = 1e-9. Vector means và vars được học trong fit_gaussian_nb bằng bao nhiêu?",
    "options": [
      "means = [3.0, 5.0], vars = [1.0 + 1e-9, 1e-9]",
      "means = [3.0, 5.0], vars = [2.0 + 1e-9, 1e-9]",
      "means = [2.0, 5.0], vars = [1.0, 0.0]",
      "means = [3.0, 5.0], vars = [1.0, 5.0]"
    ],
    "answer": 0,
    "explanation": "Cột 0 có giá trị 2 và 4 nên mean = 3.0, phương sai mẫu (chia N=2 của np.var mặc định) là ((2-3)² + (4-3)²)/2 = 1.0, cộng eps thành 1.0 + 1e-9. Cột 1 toàn 5.0 nên var = 0 + 1e-9."
  },
  {
    "id": 47,
    "week": 2,
    "topic": "Ứng dụng Định lý Bayes",
    "level": "van_dung_cao",
    "question": "Một bệnh hiếm có tỷ lệ mắc trong cộng đồng là P(Bệnh) = 0.01. Xét nghiệm nhanh có độ nhạy P(+ | Bệnh) = 0.99 nhưng tỷ lệ dương tính giả ở người khỏe là P(+ | Không bệnh) = 0.05. Nếu một người nhận kết quả dương tính (+), xác suất thực sự mắc bệnh P(Bệnh | +) gần nhất với số nào?",
    "options": [
      "99.0%",
      "95.0%",
      "16.7%",
      "50.0%"
    ],
    "answer": 2,
    "explanation": "Tử số = 0.01 × 0.99 = 0.0099. Mẫu số P(+) = 0.01 × 0.99 + 0.99 × 0.05 = 0.0099 + 0.0495 = 0.0594. Vậy P(Bệnh | +) = 0.0099 / 0.0594 = 1/6 ≈ 16.67%. Vì bệnh quá hiếm (Prior nhỏ) nên số ca báo nhầm áp đảo ca thật."
  },
  {
    "id": 48,
    "week": 2,
    "topic": "Multinomial Text NB",
    "level": "van_dung_cao",
    "question": "Trong bài Bắc-Nam (4 câu train: 3 câu B có tổng 11 từ, 1 câu N có 4 từ, từ điển 9 từ, α = 1), câu D5 có vector [2, 0, 0, 1, 0, 0, 0, 1, 0] với số lượt trong lớp B của 3 từ đó là 3, 1, 0 và trong lớp N là 0, 0, 1. Tích xác suất chưa chuẩn hóa cho lớp B là bao nhiêu?",
    "options": [
      "(3/4) · (4/20) · (2/20) · (1/20) = 0.00075",
      "(3/4) · (4/20)² · (2/20) · (1/20) = 0.00015",
      "(1/4) · (1/13)² · (1/13) · (2/13) ≈ 0.0000175",
      "(3/4) · (3/11)² · (1/11) · (0/11) = 0"
    ],
    "answer": 1,
    "explanation": "Từ thứ nhất xuất hiện 2 lần trong D5 nên lũy thừa 2: (4/20)²; từ thứ tư 1 lần: (2/20); từ thứ tám 1 lần: (1/20). Nhân với Prior P(B) = 3/4 thu được 0.75 × 0.04 × 0.1 × 0.05 = 0.00015, lớn hơn điểm lớp N nên D5 là Bắc."
  },
  {
    "id": 49,
    "week": 2,
    "topic": "Bernoulli vs Multinomial NB",
    "level": "van_dung_cao",
    "question": "Giả sử một mô hình Binary classification không có ca dương dự đoán nào (TP = 0, FP = 0) nhưng vẫn có 2 ca dương thật bị bỏ sót (FN = 2, TN = 8). Nếu quên xử lý chia cho 0 trong binary_classification_metrics, đại lượng nào gây lỗi đầu tiên và theo quy ước bài tập nên trả về gì?",
    "options": [
      "Recall bị chia cho 0 và trả về 1.0",
      "Accuracy bị chia cho 0",
      "Precision bị chia cho 0 (TP + FP = 0), quy ước trả về Precision = 0.0 và từ đó F₁ = 0.0",
      "Cả 4 chỉ số đều phải trả về 1.0"
    ],
    "answer": 2,
    "explanation": "Với TP = 0, FP = 0 thì TP + FP = 0 gây ZeroDivisionError ở Precision (trong khi Recall = 0/(0+2) = 0.0 hợp lệ). Quy ước chuẩn gán precision = 0.0 và vì prec + rec = 0 nên f1 = 0.0."
  },
  {
    "id": 50,
    "week": 2,
    "topic": "Gaussian NB",
    "level": "van_dung_cao",
    "question": "Ở một đặc trưng đơn biến x, hai lớp C₁ và C₂ có cùng xác suất tiên nghiệm P(C₁) = P(C₂) = 0.5 và cùng giá trị đầu vào x = μ₁ = μ₂ = 5.0, nhưng lớp C₁ tập trung gọn với σ₁² = 0.25 còn lớp C₂ trải rộng với σ₂² = 4.0. Mô hình Gaussian NB xếp x = 5.0 vào lớp nào?",
    "options": [
      "Lớp C₂ vì phương sai lớn hơn nên tổng diện tích lớn hơn",
      "Lớp C₁ vì phương sai nhỏ hơn nên mật độ tại đỉnh cao hơn",
      "Hai lớp có xác suất bằng hệt nhau vì x đều bằng trung bình cả hai lớp",
      "Không phân loại được vì σ₁ ≠ σ₂"
    ],
    "answer": 1,
    "explanation": "Tại x = μ, số hạng mũ bằng 0 nên ln P(x | c) = -0.5 ln(2πσ²). Vì σ₁² = 0.25 < σ₂² = 4.0 nên -0.5 ln(2πσ₁²) > -0.5 ln(2πσ₂²); đường cong Gauss hẹp hơn có đỉnh nhọn và cao hơn tại tâm."
  }
);
