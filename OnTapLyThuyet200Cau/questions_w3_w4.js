window.ML_QUIZ_BANK = window.ML_QUIZ_BANK || [];
// Tuần 3 (ID 51..75) và Tuần 4 (ID 76..100)
window.ML_QUIZ_BANK.push(
  {
    "id": 51,
    "week": 3,
    "topic": "K-NN phân loại",
    "level": "nhan_biet",
    "question": "Khác với K-NN hồi quy lấy trung bình cộng, K-NN cho bài toán phân loại quyết định nhãn dự đoán của điểm mới bằng quy tắc nào?",
    "options": [
      "Nhân các nhãn lại với nhau",
      "Biểu quyết đa số (majority voting): chọn nhãn xuất hiện nhiều nhất trong K hàng xóm gần nhất",
      "Tính tổng bình phương các nhãn hàng xóm",
      "Lấy trung vị khoảng cách"
    ],
    "answer": 1,
    "explanation": "Trong K-NN phân loại, mỗi hàng xóm trong K điểm gần nhất bỏ một phiếu cho nhãn của mình; nhãn nào chiếm đa số phiếu sẽ được chọn."
  },
  {
    "id": 52,
    "week": 3,
    "topic": "K-NN phân loại",
    "level": "nhan_biet",
    "question": "Với bài toán phân loại nhị phân (2 lớp), người ta thường chọn số hàng xóm K có tính chất gì?",
    "options": [
      "Luôn là số chẵn như 2, 4, 6",
      "Là số lẻ (3, 5, 7, ...) để tránh hòa phiếu giữa hai lớp",
      "Luôn bằng tổng số mẫu N",
      "Luôn là số nguyên tố lớn hơn 100"
    ],
    "answer": 1,
    "explanation": "Nếu chọn K chẵn như K = 4 trong bài toán 2 lớp, có thể gặp đúng 2 phiếu dương và 2 phiếu âm (hòa phiếu). Chọn K lẻ triệt tiêu khả năng hòa trong phân loại 2 lớp."
  },
  {
    "id": 53,
    "week": 3,
    "topic": "Hàm Sigmoid",
    "level": "nhan_biet",
    "question": "Công thức và miền giá trị của hàm kích hoạt Sigmoid σ(z) là gì?",
    "options": [
      "σ(z) = 1 / (1 + e^z), miền giá trị (-1, 1)",
      "σ(z) = max(0, z), miền giá trị [0, +∞)",
      "σ(z) = e^z - e^(-z), miền giá trị (-∞, +∞)",
      "σ(z) = 1 / (1 + e^(-z)), miền giá trị (0, 1)"
    ],
    "answer": 3,
    "explanation": "Hàm Sigmoid σ(z) = 1 / (1 + e^(-z)) nhận mọi số thực z ∈ (-∞, +∞) và nén trơn tru vào khoảng (0, 1) để diễn giải thành xác suất P(y = 1 | x)."
  },
  {
    "id": 54,
    "week": 3,
    "topic": "Hàm Sigmoid",
    "level": "nhan_biet",
    "question": "Đạo hàm σ'(z) của hàm Sigmoid biểu diễn theo chính σ(z) có dạng nào?",
    "options": [
      "σ'(z) = σ(z)²",
      "σ'(z) = 1 - σ(z)",
      "σ'(z) = σ(z) · (1 - σ(z))",
      "σ'(z) = ln(σ(z))"
    ],
    "answer": 2,
    "explanation": "Tính đạo hàm của (1 + e^(-z))⁻¹ cho e^(-z) / (1 + e^(-z))², tách thành [1/(1+e^(-z))] · [e^(-z)/(1+e^(-z))] = σ(z)(1 - σ(z))."
  },
  {
    "id": 55,
    "week": 3,
    "topic": "Binary Cross-Entropy",
    "level": "nhan_biet",
    "question": "Hàm mất mát Binary Cross-Entropy (Log Loss) cho N mẫu với nhãn y_i ∈ {0, 1} và xác suất dự đoán p_i ∈ (0, 1) là công thức nào?",
    "options": [
      "-(1/N) ∑ [y_i ln(p_i) + (1 - y_i) ln(1 - p_i)]",
      "(1/N) ∑ (y_i - p_i)²",
      "-(1/N) ∑ |y_i - p_i|",
      "(1/N) ∑ [y_i ln(p_i) - (1 - y_i) ln(1 - p_i)]"
    ],
    "answer": 0,
    "explanation": "Binary Cross-Entropy lấy trung bình giá trị âm của log-likelihood: khi y_i = 1 chỉ giữ -ln(p_i), khi y_i = 0 chỉ giữ -ln(1 - p_i)."
  },
  {
    "id": 56,
    "week": 3,
    "topic": "Logit & Ranh giới",
    "level": "nhan_biet",
    "question": "Tại ranh giới quyết định mặc định p = σ(z) = 0.5 của Binary Logistic Regression, giá trị z = wᵀx + b bằng bao nhiêu?",
    "options": [
      "z = -1.0",
      "z = 0.5",
      "z = 1.0",
      "z = 0"
    ],
    "answer": 3,
    "explanation": "Vì σ(0) = 1 / (1 + e⁰) = 1/2 = 0.5, nên ngưỡng p ≥ 0.5 tương đương trực tiếp với nửa không gian tuyến tính wᵀx + b ≥ 0."
  },
  {
    "id": 57,
    "week": 3,
    "topic": "Gradient Descent",
    "level": "nhan_biet",
    "question": "Với diff = p - y (trong đó p = σ(Xw + b)), gradient của Binary Cross-Entropy (kèm phạt L₂ là (λ/2)||w||₂²) theo w là biểu thức nào?",
    "options": [
      "(1/N) ∑ (p_i - y_i)²",
      "X (p - y) + λ",
      "(1/N) Xᵀ (y - p) + λ w",
      "(1/N) Xᵀ (p - y) + λ w"
    ],
    "answer": 3,
    "explanation": "Thừa số p_i(1 - p_i) ở đạo hàm BCE và đạo hàm Sigmoid tự triệt tiêu nhau hoàn toàn, còn lại ∂L_i / ∂z_i = p_i - y_i, lấy trung bình trên N mẫu thành (1/N) Xᵀ (p - y), cộng đạo hàm phạt L₂ là λ w."
  },
  {
    "id": 58,
    "week": 3,
    "topic": "Linear vs Logistic Regression",
    "level": "thong_hieu",
    "question": "Vì sao không nên dùng Linear Regression ŷ = wᵀx + b rồi cắt ngưỡng 0.5 để giải bài toán phân loại nhị phân 0/1?",
    "options": [
      "Vì đầu ra Linear Regression trải từ -∞ đến +∞ (không phải xác suất) và đường thẳng phân cách rất dễ bị kéo lệch mạnh bởi một điểm ngoại lai nằm quá xa",
      "Vì Linear Regression không tính được cho nhiều đặc trưng",
      "Vì Linear Regression luôn cho Accuracy bằng 0%",
      "Vì Linear Regression không thể dự đoán giá trị dương"
    ],
    "answer": 0,
    "explanation": "Một điểm nhãn 1 nằm rất xa buộc đường thẳng OLS phải giảm độ dốc để khỏi bị phạt MSE khổng lồ ở điểm đó, khiến ranh giới ŷ = 0.5 dịch chuyển làm đoán sai hàng loạt điểm ở giữa."
  },
  {
    "id": 59,
    "week": 3,
    "topic": "Chống Data Leakage",
    "level": "thong_hieu",
    "question": "Trong bước standardize_no_leak(X_train, X_test), vì sao ta chỉ tính mean và std trên X_train rồi dùng lại cặp số đó để biến đổi X_test?",
    "options": [
      "Để giữ cho X_test có giá trị lớn hơn X_train",
      "Vì X_test không cần chuẩn hóa",
      "Vì NumPy không tính được np.mean trên X_test",
      "Để tập huấn luyện và quy trình biến đổi không nhìn trộm phân bố của tập test (chống rò rỉ dữ liệu Data Leakage)"
    ],
    "answer": 3,
    "explanation": "Nếu tính mean và std trên cả X_train + X_test, thông tin thống kê của đề thi thật (test) đã lọt vào quá trình huấn luyện. Hơn nữa ngoài đời thực khi dự đoán từng ca mới, ta cũng không có tập test lớn để tính mean/std mới."
  },
  {
    "id": 60,
    "week": 3,
    "topic": "Chuẩn hóa Z-score",
    "level": "thong_hieu",
    "question": "Khi chuẩn hóa Z-score (X - μ) / σ, nếu một cột đặc trưng trong X_train là hằng số (mọi hàng đều bằng 5.0 nên std = 0), ta cần xử lý thế nào?",
    "options": [
      "Thay std bằng 0.0 để chia ra 0",
      "Thay std bằng 1.0 trước khi chia để kết quả chuẩn hóa của cột đó ra 0.0 thay vì NaN",
      "Thay toàn bộ cột đó bằng 1000",
      "Gán cả mean và std bằng 0"
    ],
    "answer": 1,
    "explanation": "Với cột toàn 5.0 thì X - μ = 0.0; nếu giữ σ = 0 sẽ thành phép chia 0/0 = NaN làm hỏng toàn bộ Gradient Descent. Thay σ = 1.0 giúp 0.0 / 1.0 = 0.0 sạch sẽ."
  },
  {
    "id": 61,
    "week": 3,
    "topic": "Hàm mất mát Logistic",
    "level": "thong_hieu",
    "question": "Vì sao Logistic Regression tối thiểu hóa Binary Cross-Entropy thay vì đưa hàm Sigmoid vào MSE = (1/N) ∑(y_i - σ(wᵀx_i))²?",
    "options": [
      "Vì MSE chỉ áp dụng cho dữ liệu ảnh",
      "Vì MSE không có đạo hàm",
      "Vì MSE + Sigmoid tạo hàm mất mát không lồi (lồi lõm nhiều cực tiểu địa phương), còn Binary Cross-Entropy là hàm lồi theo (w, b) giúp Gradient Descent hội tụ về cực tiểu toàn cục",
      "Vì Binary Cross-Entropy luôn bằng 0"
    ],
    "answer": 2,
    "explanation": "Đồ thị MSE kết hợp phi tuyến Sigmoid có các vùng phẳng bão hòa và cực tiểu giả dễ làm kẹt GD. Binary Cross-Entropy đảm bảo tính lồi toàn cục và giữ gradient tỷ lệ thẳng với sai số (p - y)."
  },
  {
    "id": 62,
    "week": 3,
    "topic": "Ổn định số học Sigmoid & BCE",
    "level": "thong_hieu",
    "question": "Khi cài sigmoid(z) và binary_cross_entropy(y, p) bằng NumPy, ta cần hai phép np.clip nào để tránh tràn số `inf` và `nan`?",
    "options": [
      "Chặn z trong [0, 1] và chặn p trong [-500, 500]",
      "Chặn p trong [0, 1] rồi lấy log",
      "Chặn z trong [-1, 1] và không cần chặn p",
      "Chặn z trong [-500, 500] trước np.exp(-z) và chặn p trong [1e-15, 1 - 1e-15] trước np.log"
    ],
    "answer": 3,
    "explanation": "Khi z = -1000, np.exp(1000) tràn float64 thành inf; chặn [-500, 500] chặn đứng lỗi này. Tương tự khi p = 0 hoặc p = 1, np.log(0) sinh -inf và 0 × (-inf) thành nan nên phải clip p vào [1e-15, 1 - 1e-15]."
  },
  {
    "id": 63,
    "week": 3,
    "topic": "Learning rate",
    "level": "thong_hieu",
    "question": "Khi chạy fit_logistic_gd, nếu chọn tốc độ học η (lr) quá lớn, hiện tượng nào dễ quan sát nhất trên mảng losses?",
    "options": [
      "Loss giảm chậm đều tới đúng cực tiểu",
      "Mô hình tự động dừng ở epoch đầu tiên với loss = 0",
      "Trọng số nhảy vọt qua lại hai bên đáy khiến loss dao động mạnh hoặc tăng bùng nổ thành Inf/NaN",
      "Không có gì thay đổi so với η nhỏ"
    ],
    "answer": 2,
    "explanation": "Giống bước chân quá dài khi xuống thung lũng, bước nhảy lớn vượt qua điểm đáy lên sườn đối diện cao hơn, làm hàm mất mát bật nảy dao động hoặc phân kỳ."
  },
  {
    "id": 64,
    "week": 3,
    "topic": "Batch GD vs SGD",
    "level": "thong_hieu",
    "question": "Trong notebook Tuần 3, công thức SGD viết w_new = w + eta * (y_i - z_i) * x_i, còn bài thực hành Batch GD viết w -= lr * (X.T @ (p - y)) / N. Hai công thức này liên hệ với nhau ra sao?",
    "options": [
      "Cùng hướng giảm Cross-Entropy vì +(y_i - p_i) chính là -(p_i - y_i), chỉ khác ở chỗ SGD cập nhật từng mẫu còn Batch GD lấy trung bình cả N mẫu",
      "Trái dấu hoàn toàn, một cái đi lên dốc và một cái đi xuống dốc",
      "SGD tối ưu MSE còn Batch GD tối ưu Cross-Entropy",
      "Công thức SGD không dùng hàm Sigmoid"
    ],
    "answer": 0,
    "explanation": "Với ký hiệu z_i = σ(wᵀx_i) trong notebook, ta có -(p_i - y_i) = +(y_i - p_i), nên hai quy tắc cập nhật đều đi ngược chiều gradient để giảm hàm mất mát Cross-Entropy."
  },
  {
    "id": 65,
    "week": 3,
    "topic": "Điều chuẩn L2",
    "level": "thong_hieu",
    "question": "Trong điều chuẩn L₂ của Logistic Regression (0.5 · λ · ||w||₂²), vì sao thường chỉ phạt vector trọng số w mà không phạt hệ số chặn b?",
    "options": [
      "Vì NumPy không tính được bình phương một số thực",
      "Vì đạo hàm của b² bằng 0",
      "Vì b luôn bằng 1.0 cố định",
      "Vì b là tham số kiểm soát ngưỡng dịch chung của toàn bộ dữ liệu chứ không quyết định độ nghiêng theo từng đặc trưng, nên phạt b dễ gây thiên lệch mô hình không cần thiết"
    ],
    "answer": 3,
    "explanation": "Hệ số phạt L₂ nhằm kiềm chế độ lớn trọng số w_j để đường ranh giới bớt uốn gắt theo nhiễu đặc trưng; b chỉ dịch ngưỡng cơ bản của lớp dương/âm nên không gây overfitting đặc trưng."
  },
  {
    "id": 66,
    "week": 3,
    "topic": "Hàm Sigmoid & Logit",
    "level": "van_dung_thap",
    "question": "Nếu một mẫu có xác suất dự đoán p = 0.8 (tức 80% đậu), giá trị log-odds z = ln(p / (1 - p)) bằng bao nhiêu?",
    "options": [
      "ln(0.8) ≈ -0.223",
      "4.0",
      "0.8",
      "ln(4) ≈ 1.386"
    ],
    "answer": 3,
    "explanation": "Tỷ lệ odds = p / (1 - p) = 0.8 / 0.2 = 4. Do đó log-odds z = ln(4) ≈ 1.3863. Ngược lại σ(ln 4) = 1 / (1 + 1/4) = 0.8."
  },
  {
    "id": 67,
    "week": 3,
    "topic": "Chuẩn hóa Z-score",
    "level": "van_dung_thap",
    "question": "Cho X_train = [[1.0, 5.0], [3.0, 5.0]] và X_test = [[5.0, 9.0]]. Áp dụng standardize_no_leak, ma trận X_test_scaled thu được là gì?",
    "options": [
      "[[3.0, 4.0]]",
      "[[1.0, 0.0]]",
      "[[0.0, 0.0]]",
      "[[2.0, 4.0]]"
    ],
    "answer": 0,
    "explanation": "Từ X_train tính được mean = [2.0, 5.0], raw_std = [1.0, 0.0] → thay 0.0 bằng 1.0 thành std = [1.0, 1.0]. Áp lên X_test = [5.0, 9.0]: [(5 - 2)/1, (9 - 5)/1] = [3.0, 4.0]."
  },
  {
    "id": 68,
    "week": 3,
    "topic": "Binary Cross-Entropy",
    "level": "van_dung_thap",
    "question": "Nếu mô hình đoán lấp lửng p = [0.5, 0.5] cho 2 mẫu có nhãn thật y = [1, 0], giá trị Binary Cross-Entropy bằng bao nhiêu?",
    "options": [
      "0.25",
      "0.50",
      "ln(2) ≈ 0.6931",
      "2·ln(2) ≈ 1.3863"
    ],
    "answer": 2,
    "explanation": "BCE = -0.5 × [1·ln(0.5) + 1·ln(0.5)] = -ln(0.5) = ln(2) ≈ 0.6931. Đây là mốc loss chuẩn của một mô hình đoán ngẫu nhiên 50-50."
  },
  {
    "id": 69,
    "week": 3,
    "topic": "K-NN phân loại",
    "level": "van_dung_thap",
    "question": "Với tập Giờ học - Đỗ/Trượt: x_train = [0.5, 1.0, 1.5, 4.0, 4.5, 5.0] và nhãn y = [0, 0, 0, 1, 1, 1]. Dùng K-NN (k = 3), dự đoán cho hai học viên học 1.2 giờ và 4.3 giờ là gì?",
    "options": [
      "[0, 0]",
      "[0, 1]",
      "[1, 0]",
      "[1, 1]"
    ],
    "answer": 1,
    "explanation": "Tại 1.2 giờ, 3 hàng xóm gần nhất là 1.0, 1.5, 0.5 đều mang nhãn 0 → đoán 0. Tại 4.3 giờ, 3 hàng xóm gần nhất là 4.5, 4.0, 5.0 đều mang nhãn 1 → đoán 1."
  },
  {
    "id": 70,
    "week": 3,
    "topic": "Đạo hàm Sigmoid",
    "level": "van_dung_thap",
    "question": "Tại z = 0, giá trị đạo hàm σ'(0) đạt cực đại bằng bao nhiêu?",
    "options": [
      "0.0",
      "1.0",
      "0.50",
      "0.25"
    ],
    "answer": 3,
    "explanation": "Tại z = 0, σ(0) = 0.5, suy ra σ'(0) = 0.5 × (1 - 0.5) = 0.25. Đây cũng là lý do khi qua nhiều tầng dùng Sigmoid thì gradient bị thu nhỏ tối đa 4 lần mỗi tầng."
  },
  {
    "id": 71,
    "week": 3,
    "topic": "Dự đoán Logistic",
    "level": "van_dung_thap",
    "question": "Một mô hình Logistic có w = [1.0, -2.0], b = 1.0 và dùng ngưỡng threshold = 0.5. Tại mẫu x = [3.0, 2.0], giá trị logit z và nhãn dự đoán là gì?",
    "options": [
      "z = 2.0, nhãn dự đoán = 1",
      "z = -2.0, nhãn dự đoán = 0",
      "z = 0.0, nhãn dự đoán = 1",
      "z = -1.0, nhãn dự đoán = 0"
    ],
    "answer": 2,
    "explanation": "z = 1.0×3.0 + (-2.0)×2.0 + 1.0 = 3 - 4 + 1 = 0.0. Suy ra xác suất p = σ(0) = 0.5 ≥ threshold (0.5), nên dự đoán nhãn 1."
  },
  {
    "id": 72,
    "week": 3,
    "topic": "1 bước Gradient Descent",
    "level": "van_dung_cao",
    "question": "Cho 2 mẫu 1 chiều (x₁=1, y₁=0) và (x₂=3, y₂=1). Khởi tạo w = 0, b = 0, tốc độ học η = 1.0, λ = 0. Sau đúng 1 bước Batch Gradient Descent, cặp (w_mới, b_mới) là bao nhiêu?",
    "options": [
      "w_mới = 1.0, b_mới = 0.5",
      "w_mới = -0.5, b_mới = 0.0",
      "w_mới = 0.5, b_mới = 0.0",
      "w_mới = 0.25, b_mới = -0.25"
    ],
    "answer": 2,
    "explanation": "Với w=0, b=0 thì p₁ = p₂ = 0.5, nên p - y = [0.5, -0.5]. dW = (1×0.5 + 3×(-0.5))/2 = -0.5; db = (0.5 - 0.5)/2 = 0.0. Cập nhật: w_mới = 0 - 1×(-0.5) = 0.5, b_mới = 0.0."
  },
  {
    "id": 73,
    "week": 3,
    "topic": "Phạt Binary Cross-Entropy",
    "level": "van_dung_cao",
    "question": "So sánh mức phạt BCE trên 1 mẫu có nhãn thật y = 1: trường hợp A dự đoán p = 0.9 và trường hợp B tự tin sai với p = 0.01. Mức phạt ở B gấp xấp xỉ bao nhiêu lần ở A?",
    "options": [
      "Gấp khoảng 2 lần",
      "Gấp khoảng 9 lần",
      "Gấp khoảng 43.7 lần",
      "Bằng nhau"
    ],
    "answer": 2,
    "explanation": "Mức phạt A = -ln(0.9) ≈ 0.10536; mức phạt B = -ln(0.01) = ln(100) ≈ 4.60517. Tỷ số 4.60517 / 0.10536 ≈ 43.7 lần: càng tự tin vào đáp án sai càng bị Cross-Entropy phạt rất nặng."
  },
  {
    "id": 74,
    "week": 3,
    "topic": "K-NN hòa phiếu & tie-break",
    "level": "van_dung_cao",
    "question": "Nếu lỡ chọn k = 4 cho 2 lớp và nhận 4 nhãn hàng xóm [1, 0, 1, 0], cách viết `vals, counts = np.unique(lbls, return_counts=True); vals[np.argmax(counts)]` trong bài thực hành trả về nhãn nào?",
    "options": [
      "Luôn trả về 1",
      "Luôn trả về 0 vì np.unique sắp vals tăng dần [0, 1] và np.argmax trả về vị trí đầu tiên có count lớn nhất",
      "Chọn ngẫu nhiên 0 hoặc 1",
      "Báo lỗi ValueError"
    ],
    "answer": 1,
    "explanation": "np.unique luôn trả về vals đã sắp tăng dần [0, 1] với counts = [2, 2]. Theo tài liệu NumPy, np.argmax trả về chỉ số đầu tiên đạt giá trị lớn nhất (index 0 → nhãn 0), tạo hành vi tie-break nhất quán."
  },
  {
    "id": 75,
    "week": 3,
    "topic": "Thay đổi ngưỡng threshold",
    "level": "van_dung_cao",
    "question": "Trong Admission_Predict.csv, nếu giữ nguyên w, b đã học nhưng tăng ngưỡng threshold từ 0.5 lên 0.8 (chỉ khi p ≥ 0.8 mới báo đậu), điều gì thường xảy ra với số lượng dự đoán dương và hai chỉ số Precision, Recall?",
    "options": [
      "Tăng cả Precision lẫn Recall của lớp 1",
      "Recall tăng còn Precision bằng 0",
      "Ít ca được dự đoán là 1 hơn; Recall của lớp 1 giảm (dễ sót ca đậu thật), còn Precision của lớp 1 thường tăng (ca nào báo đậu thì rất chắc chắn)",
      "Không làm thay đổi kết quả phân loại"
    ],
    "answer": 2,
    "explanation": "Siết ngưỡng từ 0.5 lên 0.8 khiến điều kiện vào lớp 1 khắt khe hơn: nhiều hồ sơ thật sự đậu có p ∈ [0.5, 0.8) bị loại (FN tăng → Recall giảm), bù lại số ca được chọn ít bị nhầm (FP giảm → Precision thường tăng)."
  },
  {
    "id": 76,
    "week": 4,
    "topic": "Hàm Softmax",
    "level": "nhan_biet",
    "question": "Tính chất nào sau đây đúng với vector xác suất P = softmax(z) của C lớp?",
    "options": [
      "Mỗi phần tử P_c ∈ (-1, 1) và tổng các phần tử bằng 0",
      "Mỗi phần tử P_c ∈ (0, 1) (hoặc ≥ 0) và tổng ∑ P_c = 1.0",
      "Chỉ có duy nhất 1 phần tử bằng 1.0 và các phần tử khác bằng 0.0",
      "Tổng bình phương các phần tử bằng 1.0"
    ],
    "answer": 1,
    "explanation": "Hàm mũ e^(z_c) luôn dương và phép chia cho ∑ e^(z_k) chuẩn hóa tổng toàn bộ C xác suất về đúng 1.0, tạo thành một phân phối xác suất hợp lệ trên C lớp."
  },
  {
    "id": 77,
    "week": 4,
    "topic": "Softmax Regression",
    "level": "nhan_biet",
    "question": "Theo quy ước hàng X có shape (N, d) trong bài thực hành Ngày 4 cho bài toán C lớp, ma trận trọng số W và vector bias b có shape lần lượt là gì?",
    "options": [
      "W shape (d, C), b shape (C,)",
      "W shape (C, d), b shape (N,)",
      "W shape (d, 1), b shape (1,)",
      "W shape (N, C), b shape (d,)"
    ],
    "answer": 0,
    "explanation": "Phép nhân X @ W + b cho kết quả Z shape (N, C) nên W phải có shape (d, C) và b có shape (C,) để broadcast theo từng hàng mẫu."
  },
  {
    "id": 78,
    "week": 4,
    "topic": "Mã hóa One-Hot",
    "level": "nhan_biet",
    "question": "Với bài toán 4 lớp và chỉ số lớp thật của mẫu i là y_idx = 2 (đánh số từ 0), vector One-Hot tương ứng là gì?",
    "options": [
      "[0, 1, 0, 0]",
      "[0, 0, 1, 0]",
      "[1, 1, 0, 0]",
      "[2, 2, 2, 2]"
    ],
    "answer": 1,
    "explanation": "Vector One-Hot dài C = 4 chỉ bật số 1.0 tại đúng vị trí chỉ số 2 (phần tử thứ 3 tính từ 0), các vị trí còn lại đều bằng 0.0."
  },
  {
    "id": 79,
    "week": 4,
    "topic": "Categorical Cross-Entropy",
    "level": "nhan_biet",
    "question": "Với ma trận One-Hot Y shape (N, C) và ma trận xác suất P shape (N, C), công thức Categorical Cross-Entropy trên N mẫu là gì?",
    "options": [
      "-∑ᵢ max_c(P_{i,c})",
      "-(1/(N·C)) ∑ᵢ ∑_c Y_{i,c} ln(P_{i,c})",
      "(1/N) ∑ᵢ ∑_c (Y_{i,c} - P_{i,c})²",
      "-(1/N) ∑ᵢ ∑_c Y_{i,c} ln(P_{i,c})"
    ],
    "answer": 3,
    "explanation": "Mỗi hàng của Y chỉ có đúng 1 số 1.0 ở lớp thật, nên tổng theo cột lấy đúng -ln(P_{i, y_i}), sau đó lấy trung bình trên N mẫu (chia cho N chứ không chia thêm cho C)."
  },
  {
    "id": 80,
    "week": 4,
    "topic": "Gradient Softmax",
    "level": "nhan_biet",
    "question": "Với diff = (P - Y_onehot) / N (shape (N, C)) và điều chuẩn L₂ hệ số l2, công thức đúng của dW và db trong Softmax Regression là gì?",
    "options": [
      "dW = X @ diff.T; db = np.mean(diff)",
      "dW = diff @ X + l2 * W; db = np.sum(diff, axis=1)",
      "dW = X.T @ diff + l2 * W; db = np.sum(diff, axis=0)",
      "dW = (P - Y_onehot) + l2 * W; db = 0"
    ],
    "answer": 2,
    "explanation": "X.T shape (d, N) nhân diff shape (N, C) ra dW đúng shape (d, C) của W, cộng thêm l2 * W. Còn db là tổng cột của diff dọc theo N hàng (axis=0) ra shape (C,)."
  },
  {
    "id": 81,
    "week": 4,
    "topic": "Độ đo đa lớp",
    "level": "nhan_biet",
    "question": "Macro F₁ cho bài toán C lớp được tính như thế nào?",
    "options": [
      "Lấy F₁ của riêng lớp có nhiều mẫu nhất",
      "Tính riêng F₁ cho từng lớp c ∈ {0..C-1} rồi lấy trung bình cộng đều trên cả C lớp",
      "Lấy tích tất cả F₁ của các lớp",
      "Luôn bằng đúng Accuracy"
    ],
    "answer": 1,
    "explanation": "Macro Average tính Precision_c, Recall_c, F₁_c độc lập cho mỗi lớp rồi chia đều cho C, xem vai trò mọi lớp ngang nhau bất kể số mẫu nhiều hay ít."
  },
  {
    "id": 82,
    "week": 4,
    "topic": "Numerical Gradient Checking",
    "level": "nhan_biet",
    "question": "Công thức sai phân trung tâm để kiểm tra đạo hàm số tại tham số θ với bước nhỏ ε = 10⁻⁶ là gì?",
    "options": [
      "(L(θ + ε) - L(θ)) / ε",
      "(L(θ + ε) - L(θ - ε)) / (2ε)",
      "(L(θ + ε) + L(θ - ε)) / 2",
      "L(θ) / ε"
    ],
    "answer": 1,
    "explanation": "Sai phân trung tâm [L(θ + ε) - L(θ - ε)] / (2ε) cho độ chính xác bậc O(ε²) cao hơn hẳn sai phân một phía, dùng đối chiếu trực tiếp với dW, db giải tích."
  },
  {
    "id": 83,
    "week": 4,
    "topic": "Softmax Stable Trick",
    "level": "thong_hieu",
    "question": "Vì sao phép trừ m = max(z) trước khi tính np.exp(z - m) trong Softmax giúp chống tràn số mà vẫn cho ra kết quả xác suất giống hệt ban đầu?",
    "options": [
      "Vì trừ m biến đổi mọi số âm thành số dương lớn hơn 1",
      "Vì e^(z_c - m) / ∑ e^(z_k - m) rút gọn được thừa số chung e^(-m) ở cả tử và mẫu, đồng thời mọi số mũ z_k - m ≤ 0 nên exp luôn nằm trong (0, 1]",
      "Vì tổng mẫu số luôn bị ép bằng C",
      "Vì m làm đạo hàm bằng 0"
    ],
    "answer": 1,
    "explanation": "Nhân hoặc chia cả tử và mẫu cho e^(-m) ≠ 0 không làm đổi phân số. Sau khi trừ m = max(z), phần tử lớn nhất có số mũ bằng 0 (e⁰ = 1) và các phần tử khác ≤ 0, nên không bao giờ bị tràn `inf` và mẫu số luôn ≥ 1."
  },
  {
    "id": 84,
    "week": 4,
    "topic": "Mã hóa nhãn glass.csv",
    "level": "thong_hieu",
    "question": "Bộ dữ liệu glass.csv có các nhãn nguyên thủy là [1, 2, 3, 5, 6, 7] (thiếu số 4). Nếu bỏ qua encode_labels mà truyền thẳng y = 7 vào ma trận One-Hot 6 cột, lỗi gì sẽ xảy ra?",
    "options": [
      "Mô hình tự động thêm lớp số 4",
      "Chương trình báo IndexError vì cột hợp lệ chỉ chạy từ 0 đến 5 trong khi chỉ số nhãn lên tới 6 và 7",
      "Không lỗi gì và Accuracy tăng lên",
      "Cross-Entropy trả về số âm"
    ],
    "answer": 1,
    "explanation": "Ma trận One-Hot 6 lớp chỉ có chỉ số cột 0..5. Việc chuẩn hóa qua `classes, y_idx = np.unique(y, return_inverse=True)` map gọn [1,2,3,5,6,7] thành [0,1,2,3,4,5], rồi dự đoán dùng `classes[idx]` để trả về đúng nhãn gốc."
  },
  {
    "id": 85,
    "week": 4,
    "topic": "Lỗi phổ biến Cross-Entropy",
    "level": "thong_hieu",
    "question": "Khi cài categorical_cross_entropy(Y_onehot, P) trong NumPy, nếu viết `-np.mean(Y_onehot * np.log(P))` thay cho `-np.sum(Y_onehot * np.log(P)) / N`, kết quả bị sai lệch thế nào?",
    "options": [
      "Không sai lệch gì",
      "Kết quả bị nhỏ đi đúng C lần vì np.mean lấy tổng chia cho toàn bộ N × C phần tử thay vì chỉ chia cho N mẫu",
      "Kết quả bị lớn hơn C lần",
      "Chỉ sai khi C = 2"
    ],
    "answer": 1,
    "explanation": "Y_onehot có N × C ô nên np.mean chia cho N·C. Trong khi mỗi mẫu chỉ có 1 vị trí bằng 1, mất mát trung bình trên mỗi mẫu phải chia đúng cho N = len(Y_onehot)."
  },
  {
    "id": 86,
    "week": 4,
    "topic": "Quy ước hàng vs cột Tuần 4",
    "level": "thong_hieu",
    "question": "Khi đối chiếu bài thực hành Tuần 4 (dùng X shape (N, d)) với notebook mẫu (dùng X_bar shape (d+1, N)), sự khác biệt khi gọi np.max, np.sum trong softmax và np.argmax trong predict là gì?",
    "options": [
      "Cả hai đều luôn dùng axis=1",
      "Cả hai đều luôn dùng axis=0",
      "Trong quy ước hàng (N, C) ta tính dọc theo cột lớp là axis=1, còn quy ước cột (C, N) tính theo axis=0",
      "Quy ước cột không thể tính được Softmax"
    ],
    "answer": 2,
    "explanation": "Softmax và argmax luôn chạy dọc theo trục chứa C lớp: ở shape (N, C) các lớp nằm trên cột (axis=1), còn ở shape (C, N) các lớp nằm trên hàng (axis=0)."
  },
  {
    "id": 87,
    "week": 4,
    "topic": "Macro F1 vs Accuracy",
    "level": "thong_hieu",
    "question": "Trên một tập dữ liệu gồm 95% mẫu lớp A và 5% mẫu lớp B, một mô hình lười luôn dự đoán tất cả là lớp A đạt Accuracy = 95%. Macro F₁ của mô hình này phản ánh sự yếu kém đó ra sao?",
    "options": [
      "Macro F₁ cũng bằng 95% nên không phát hiện ra",
      "Lớp B có TP_B = 0 nên F₁_B = 0, kéo Macro F₁ tụt xuống dưới 50% dù Accuracy tới 95%",
      "Macro F₁ bằng 100%",
      "Macro F₁ báo lỗi chia 0 toàn bộ"
    ],
    "answer": 1,
    "explanation": "Lớp A đạt F₁_A ≈ 0.974 nhưng lớp B có Precision_B = Recall_B = F₁_B = 0.0, nên trung bình cộng Macro F₁ = (0.974 + 0) / 2 ≈ 0.487, lật tẩy ngay mô hình đoán phiến diện."
  },
  {
    "id": 88,
    "week": 4,
    "topic": "Keepdims trong NumPy",
    "level": "thong_hieu",
    "question": "Trong `softmax_stable(Z)` với Z là ma trận 2D shape (N, C), nếu viết `Z - np.max(Z, axis=1)` mà quên `keepdims=True`, lỗi gì xảy ra?",
    "options": [
      "Nếu N ≠ C sẽ báo ValueError do không broadcast được shape (N, C) với (N,); nguy hiểm hơn nếu N == C phép trừ vẫn chạy ngầm theo chiều sai hoàn toàn",
      "Trừ đúng như mong đợi",
      "Tự động cộng thêm bias",
      "Không ảnh hưởng kết quả"
    ],
    "answer": 0,
    "explanation": "np.max(Z, axis=1) không có keepdims trả về shape (N,). Khi N == C (ma trận vuông), NumPy broadcast (N,) thành (1, N) theo từng cột thay vì từng hàng! Thêm `keepdims=True` giữ shape (N, 1) luôn an toàn."
  },
  {
    "id": 89,
    "week": 4,
    "topic": "Mini-Batch Gradient Descent",
    "level": "thong_hieu",
    "question": "Trong vòng lặp Mini-Batch GD của fit_softmax_minibatch, vì sao mỗi đầu epoch nên xáo trộn ngẫu nhiên thứ tự dữ liệu bằng rng.permutation(N)?",
    "options": [
      "Để tăng số lượng mẫu dữ liệu lên gấp đôi",
      "Để tránh các mini-batch liên tiếp toàn chứa 1 lớp duy nhất (như Iris xếp 50 Setosa đầu tiên) khiến gradient bị giật lệch qua lại",
      "Để loại bỏ các nhãn hiếm",
      "Để bắt buộc dùng chung một mini-batch mãi mãi"
    ],
    "answer": 1,
    "explanation": "Dữ liệu gốc như iris.csv thường xếp gom theo từng lớp liên tiếp. Nếu không xáo trộn trước khi cắt mini-batch, batch đầu toàn Setosa sẽ kéo trọng số nghiêng hẳn về Setosa rồi batch sau lại kéo ngược lại."
  },
  {
    "id": 90,
    "week": 4,
    "topic": "Confusion Matrix đa lớp",
    "level": "thong_hieu",
    "question": "Với ma trận nhầm lẫn cm shape (C, C) trong đó hàng i là lớp thật i và cột j là lớp dự đoán j, tổng tất cả phần tử trên cột c trừ phần tử đường chéo cm[c, c] bằng đại lượng nào của lớp c?",
    "options": [
      "TP_c",
      "FN_c",
      "TN_c",
      "FP_c"
    ],
    "answer": 3,
    "explanation": "Cột c chứa toàn bộ các mẫu được mô hình đoán thành lớp c. Ngoài phần tử đúng cm[c, c] (TP_c), tất cả các ô khác trong cột c đều có nhãn thật khác c nhưng bị đoán nhầm vào c, tức tổng FP_c."
  },
  {
    "id": 91,
    "week": 4,
    "topic": "Mã hóa nhãn",
    "level": "van_dung_thap",
    "question": "Cho mảng nhãn y = [7, 1, 5, 1, 3, 2, 6]. Hàm `encode_labels(y)` dùng `np.unique(..., return_inverse=True)` trả về `classes` và `y_idx` là gì?",
    "options": [
      "classes = [7, 1, 5, 3, 2, 6], y_idx = [0, 1, 2, 1, 3, 4, 5]",
      "classes = [1, 2, 3, 4, 5, 6, 7], y_idx = [6, 0, 4, 0, 2, 1, 5]",
      "classes = [1, 2, 3, 5, 6, 7], y_idx = [5, 0, 3, 0, 2, 1, 4]",
      "classes = [1, 2, 3, 5, 6, 7], y_idx = [6, 0, 4, 0, 2, 1, 5]"
    ],
    "answer": 2,
    "explanation": "np.unique tự động sắp xếp phần tử duy nhất tăng dần: classes = [1, 2, 3, 5, 6, 7] (vị trí 0..5). Khi đó số 7 đứng ở vị trí 5, số 1 ở vị trí 0, số 5 ở vị trí 3, số 3 ở vị trí 2, số 2 ở vị trí 1, số 6 ở vị trí 4."
  },
  {
    "id": 92,
    "week": 4,
    "topic": "Hàm Softmax",
    "level": "van_dung_thap",
    "question": "Cho vector logits z = [2.0, 1.0, 0.0] (với e⁰ = 1, e⁻¹ ≈ 0.3679, e⁻² ≈ 0.1353). Xác suất Softmax của lớp đầu tiên gần nhất với giá trị nào?",
    "options": [
      "0.500",
      "0.665",
      "0.731",
      "0.881"
    ],
    "answer": 1,
    "explanation": "Trừ max = 2 được [0, -1, -2]. Tổng hàm mũ = 1 + 0.3679 + 0.1353 = 1.5032. Xác suất lớp đầu = 1.0 / 1.5032 ≈ 0.6652."
  },
  {
    "id": 93,
    "week": 4,
    "topic": "Softmax Stable Trick",
    "level": "van_dung_thap",
    "question": "Khi truyền vector logits khổng lồ z = [100002.0, 100001.0, 100000.0] vào softmax_stable, xác suất đầu ra thu được so với vector z₀ = [2.0, 1.0, 0.0] như thế nào?",
    "options": [
      "Bị tràn thành [nan, nan, nan]",
      "Giống hệt kết quả của [2.0, 1.0, 0.0] là [0.6652, 0.2447, 0.0900]",
      "Tăng lên sát [1.0, 0.0, 0.0]",
      "Bằng đều [0.3333, 0.3333, 0.3333]"
    ],
    "answer": 1,
    "explanation": "Trừ đi max = 100002.0 đưa z về đúng [0.0, -1.0, -2.0], giống hệt phép dịch của z₀ sau khi trừ 2.0, nên xác suất đầu ra trùng khớp tuyệt đối."
  },
  {
    "id": 94,
    "week": 4,
    "topic": "Categorical Cross-Entropy",
    "level": "van_dung_thap",
    "question": "Cho 2 mẫu có One-Hot Y = [[1, 0, 0], [0, 1, 0]] và xác suất dự đoán P = [[1.0, 0.0, 0.0], [0.25, 0.5, 0.25]]. Giá trị Categorical Cross-Entropy bằng bao nhiêu?",
    "options": [
      "0.0",
      "-ln(0.25) / 2 ≈ 0.6931",
      "-ln(0.5) ≈ 0.6931",
      "-ln(0.5) / 2 ≈ 0.3466"
    ],
    "answer": 3,
    "explanation": "Mẫu 1 có xác suất lớp đúng = 1.0 nên mất mát là -ln(1) = 0. Mẫu 2 có xác suất lớp đúng = 0.5 nên mất mát là -ln(0.5). Trung bình 2 mẫu bằng -ln(0.5)/2 ≈ 0.3466."
  },
  {
    "id": 95,
    "week": 4,
    "topic": "Gradient Softmax",
    "level": "van_dung_thap",
    "question": "Xét 1 mẫu (N = 1, l2 = 0) với đặc trưng x = [2.0, -1.0], nhãn One-Hot y = [1, 0, 0] và mô hình đoán P = [0.6, 0.3, 0.1]. Vector db = ∂L/∂b có giá trị bằng bao nhiêu?",
    "options": [
      "[-0.4, 0.3, 0.1]",
      "[0.6, 0.3, 0.1]",
      "[0.4, -0.3, -0.1]",
      "[-1.0, 0.0, 0.0]"
    ],
    "answer": 0,
    "explanation": "Với N = 1 thì db = diff = P - Y = [0.6 - 1.0, 0.3 - 0.0, 0.1 - 0.0] = [-0.4, 0.3, 0.1]. Lưu ý tổng các thành phần của db luôn bằng 0."
  },
  {
    "id": 96,
    "week": 4,
    "topic": "Macro Metrics đa lớp",
    "level": "van_dung_thap",
    "question": "Xét ma trận nhầm lẫn 3 lớp (lớp 1, 2, 5): y_true = [1, 1, 2, 2, 5, 5], y_pred = [1, 2, 2, 2, 5, 1]. Tính Macro F₁ gần nhất với số nào?",
    "options": [
      "0.656",
      "0.667",
      "0.750",
      "0.833"
    ],
    "answer": 0,
    "explanation": "Lớp 1: TP=1, FP=1, FN=1 → F₁ = 0.5. Lớp 2: TP=2, FP=1, FN=0 → P=2/3, R=1 → F₁ = 0.8. Lớp 5: TP=1, FP=0, FN=1 → P=1, R=0.5 → F₁ = 2/3. Trung bình (0.5 + 0.8 + 2/3) / 3 ≈ 0.6556."
  },
  {
    "id": 97,
    "week": 4,
    "topic": "Softmax là tổng quát hóa Sigmoid",
    "level": "van_dung_cao",
    "question": "Khi số lớp C = 2 với logits z = [z₀, z₁], biểu thức xác suất P₀ của Softmax bằng bao nhiêu nếu viết theo hàm Sigmoid σ?",
    "options": [
      "σ(z₀ - z₁)",
      "σ(z₀)",
      "σ(z₀ + z₁)",
      "1 - σ(z₀)"
    ],
    "answer": 0,
    "explanation": "P₀ = e^(z₀) / (e^(z₀) + e^(z₁)). Chia cả tử và mẫu cho e^(z₀) thu được 1 / (1 + e^(-(z₀ - z₁))) = σ(z₀ - z₁). Như vậy Logistic Regression chính là trường hợp riêng 2 lớp của Softmax."
  },
  {
    "id": 98,
    "week": 4,
    "topic": "Cập nhật gradient trên 1 mẫu",
    "level": "van_dung_cao",
    "question": "Tiếp tục tình huống câu 95 (x = [2.0, -1.0], P - Y = [-0.4, 0.3, 0.1], N = 1, l2 = 0), phần tử dW[0, 0] (dòng đặc trưng 0, cột lớp 0) bằng bao nhiêu và trọng số W[0, 0] tăng hay giảm sau bước W -= lr * dW?",
    "options": [
      "dW[0, 0] = -0.8, nên W[0, 0] tăng thêm 0.8 · lr",
      "dW[0, 0] = -0.8, nên W[0, 0] giảm đi 0.8 · lr",
      "dW[0, 0] = +0.8, nên W[0, 0] giảm đi 0.8 · lr",
      "dW[0, 0] = +0.4, nên W[0, 0] giữ nguyên"
    ],
    "answer": 0,
    "explanation": "dW = xᵀ · diff → dW[0, 0] = 2.0 × (-0.4) = -0.8. Vì công thức cập nhật là W -= lr * dW nên trừ số âm sẽ CỘNG thêm 0.8·lr, giúp nâng điểm cho lớp đúng (lớp 0) ở mẫu x[0] > 0."
  },
  {
    "id": 99,
    "week": 4,
    "topic": "Gradient Softmax với L2",
    "level": "van_dung_cao",
    "question": "Nếu một trọng số W[r, c] có gradient dữ liệu (Xᵀ · diff)[r, c] = 0.0, nhưng trong `softmax_loss_and_grad` ta bật `l2 = 0.1` và hiện tại W[r, c] = 2.0, độ lớn gradient số (Numerical Gradient Check) ở vị trí (r, c) phải bằng bao nhiêu?",
    "options": [
      "0.0",
      "0.1",
      "0.4",
      "0.2"
    ],
    "answer": 3,
    "explanation": "Số hạng phạt là 0.5 × l2 × W², đạo hàm theo W[r, c] đúng bằng l2 × W[r, c] = 0.1 × 2.0 = 0.2. Đây là lỗi hay gặp nếu học viên thêm 0.5 * l2 * sum(W²) vào loss nhưng quên + l2 * W vào dW."
  },
  {
    "id": 100,
    "week": 4,
    "topic": "Độ đo đa lớp",
    "level": "van_dung_cao",
    "question": "Cùng dữ liệu câu 96 có ma trận nhầm lẫn 3 lớp (tổng 6 mẫu): TP = [1, 2, 1], cột đoán đúng [1, 2, 1]. So sánh Accuracy và Macro Recall của kết quả này.",
    "options": [
      "Accuracy = 0.500, Macro Recall = 0.800",
      "Accuracy = 4/6 ≈ 0.667, Macro Recall = (0.5 + 1.0 + 0.5)/3 = 2/3 ≈ 0.667",
      "Accuracy = 0.667, Macro Recall = 0.500",
      "Macro Recall luôn nhỏ hơn Accuracy"
    ],
    "answer": 1,
    "explanation": "Khi mọi lớp có số mẫu thật bằng nhau (mỗi lớp 2 mẫu trong 6 mẫu), trung bình cộng Recall từng lớp bằng đúng tổng TP chia tổng số mẫu N, tức Macro Recall = Accuracy = 4/6 ≈ 0.667."
  }
);
