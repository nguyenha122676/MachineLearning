window.ML_QUIZ_BANK = window.ML_QUIZ_BANK || [];
// Tuần 5 (ID 101..125) và Tuần 6 (ID 126..150)
window.ML_QUIZ_BANK.push(
  {
    "id": 101,
    "week": 5,
    "topic": "Bản chất PCA",
    "level": "nhan_biet",
    "question": "Thuật toán PCA (Principal Component Analysis) thuộc nhóm phương pháp học nào?",
    "options": [
      "Giảm chiều có giám sát vì cần biết nhãn y",
      "Phân loại nhị phân tuyến tính",
      "Giảm chiều không giám sát vì chỉ dùng ma trận đặc trưng X, không dùng nhãn y",
      "Hồi quy đa biến"
    ],
    "answer": 2,
    "explanation": "PCA chỉ dựa trên cấu trúc phương sai và hiệp phương sai của dữ liệu đầu vào X để tìm các trục chính mới, hoàn toàn không đụng tới nhãn y."
  },
  {
    "id": 102,
    "week": 5,
    "topic": "Trục chính PCA",
    "level": "nhan_biet",
    "question": "Trục thành phần chính thứ nhất (PC1) trong PCA được chọn theo tiêu chuẩn nào?",
    "options": [
      "Hướng mà hình chiếu của dữ liệu lên đó có phương sai nhỏ nhất",
      "Hướng đi qua mẫu đầu tiên trong tập train",
      "Hướng mà hình chiếu của dữ liệu lên đó có phương sai lớn nhất",
      "Hướng song song với trục x₁ ban đầu"
    ],
    "answer": 2,
    "explanation": "PC1 đi qua tâm dữ liệu theo phương giữ lại độ trải rộng (phương sai) lớn nhất của dữ liệu, để hạn chế tối đa thông tin bị mất khi chiếu."
  },
  {
    "id": 103,
    "week": 5,
    "topic": "Centering & Hiệp phương sai",
    "level": "nhan_biet",
    "question": "Sau khi dịch tâm X_c = X_train - μ (shape (N, d)), công thức ma trận hiệp phương sai mẫu không chệch C (shape (d, d)) là gì?",
    "options": [
      "C = (1 / (N - 1)) · X_c · X_cᵀ",
      "C = X_c + X_cᵀ",
      "C = (1 / d) · X_cᵀ · X_c",
      "C = (1 / (N - 1)) · X_cᵀ · X_c"
    ],
    "answer": 3,
    "explanation": "X_c shape (N, d) nên X_cᵀ @ X_c có kích thước (d, d), chia cho (N - 1) bậc tự do tạo ra ma trận hiệp phương sai mẫu đối xứng."
  },
  {
    "id": 104,
    "week": 5,
    "topic": "Giải PCA bằng eigh",
    "level": "nhan_biet",
    "question": "Hàm `np.linalg.eigh(C)` trong NumPy trả về các trị riêng theo thứ tự nào?",
    "options": [
      "Giảm dần từ lớn nhất đến nhỏ nhất",
      "Chỉ trả về đúng 1 trị riêng lớn nhất",
      "Ngẫu nhiên không có thứ tự",
      "Tăng dần từ nhỏ nhất đến lớn nhất"
    ],
    "answer": 3,
    "explanation": "np.linalg.eigh luôn sắp xếp trị riêng tăng dần. Vì PCA cần các trục có phương sai lớn nhất đứng đầu, ta bắt buộc phải đảo ngược `[::-1]` cho cả trị riêng và các cột vector riêng."
  },
  {
    "id": 105,
    "week": 5,
    "topic": "SVD và Trị riêng",
    "level": "nhan_biet",
    "question": "Khi phân rã giá trị kỳ dị ma trận đã dịch tâm X_c = U Σ Vᵀ, mối liên hệ chính xác giữa trị riêng λ_i của ma trận hiệp phương sai C và giá trị kỳ dị S_i là gì?",
    "options": [
      "λ_i = S_i",
      "λ_i = S_i² / (N - 1)",
      "λ_i = √(S_i) / N",
      "λ_i = S_i · (N - 1)"
    ],
    "answer": 1,
    "explanation": "Từ C = X_cᵀ X_c / (N - 1) = V (Σ² / (N - 1)) Vᵀ, suy ra các trị riêng của C bằng đúng S_i² / (N - 1) và các cột V (hàng của Vᵀ) chính là các vector riêng."
  },
  {
    "id": 106,
    "week": 5,
    "topic": "Chiếu và Khôi phục PCA",
    "level": "nhan_biet",
    "question": "Với `components` W_k shape (k, d) và `mean` μ shape (d,), công thức chiếu `pca_transform(X, model)` biến X shape (M, d) thành Z shape (M, k) là gì?",
    "options": [
      "Z = X @ W_k",
      "Z = W_k @ Xᵀ - μ",
      "Z = (X + μ) @ W_k",
      "Z = (X - μ) @ W_kᵀ"
    ],
    "answer": 3,
    "explanation": "Ta phải trừ vector trung bình μ học từ tập train trước rồi mới nhân với W_kᵀ (shape (d, k)) để ra tọa độ mới Z shape (M, k)."
  },
  {
    "id": 107,
    "week": 5,
    "topic": "Khôi phục PCA",
    "level": "nhan_biet",
    "question": "Công thức khôi phục dữ liệu gần đúng `pca_inverse_transform(Z, model)` từ Z shape (M, k) về không gian gốc d chiều là gì?",
    "options": [
      "X_hat = Z @ W_kᵀ - μ",
      "X_hat = Z @ W_k + μ",
      "X_hat = (Z - μ) @ W_k",
      "X_hat = Z @ pinv(W_k)"
    ],
    "answer": 1,
    "explanation": "Z (M, k) nhân W_k (k, d) đưa tọa độ trở lại hệ trục gốc chưa dịch tâm, sau đó cộng trả lại vector trung bình μ để thu về X_hat shape (M, d)."
  },
  {
    "id": 108,
    "week": 5,
    "topic": "Tỷ lệ phương sai giải thích",
    "level": "nhan_biet",
    "question": "Tỷ lệ phương sai giải thích (Explained Variance Ratio) của thành phần chính thứ i là gì?",
    "options": [
      "EVR_i = λ_i / ∑_{j=1}^d λ_j",
      "EVR_i = λ_i / λ_1",
      "EVR_i = √(λ_i)",
      "EVR_i = (N - 1) · λ_i"
    ],
    "answer": 0,
    "explanation": "Tổng tất cả d trị riêng ∑ λ_j bằng tổng phương sai toàn dữ liệu. EVR_i là tỷ phần đóng góp của trục thứ i trong tổng phương sai đó."
  },
  {
    "id": 109,
    "week": 5,
    "topic": "Feature Extraction vs Selection",
    "level": "thong_hieu",
    "question": "Điểm khác biệt cốt lõi giữa trích xuất đặc trưng bằng PCA (Feature Extraction) và chọn đặc trưng thủ công (Feature Selection) là gì?",
    "options": [
      "PCA giữ nguyên các cột ban đầu không sửa gì",
      "Feature Selection chỉ giữ lại một tập con các cột gốc, còn PCA kết hợp tuyến tính toàn bộ cột gốc thành hệ trục mới trực giao hoàn toàn với nhau",
      "PCA xóa các hàng mẫu thay vì cột",
      "Feature Selection yêu cầu tính trị riêng"
    ],
    "answer": 1,
    "explanation": "Mỗi thành phần chính PC1, PC2 là tổ hợp tuyến tính của tất cả đặc trưng gốc (ví dụ gộp chiều cao, sải tay, chân thành một trục chung 'tầm vóc'), thay vì chỉ giữ 1 cột và vứt 2 cột kia."
  },
  {
    "id": 110,
    "week": 5,
    "topic": "Chuẩn hóa trước PCA",
    "level": "thong_hieu",
    "question": "Nếu một bảng dữ liệu có cột chiều cao đo bằng milimet (1600 đến 1850) và cột cân nặng đo bằng kg (50 đến 80), chuyện gì xảy ra nếu quên chuẩn hóa Z-score trước khi chạy PCA?",
    "options": [
      "PCA vẫn tự cân bằng cả hai cột như nhau",
      "Phương sai cột milimet lớn gấp hàng chục nghìn lần cột kg nên PC1 bị kéo gần như trùng khít vào cột milimet, làm mất thông tin cột kg",
      "Ma trận hiệp phương sai không đối xứng nữa",
      "Số thành phần chính tối đa giảm còn 1"
    ],
    "answer": 1,
    "explanation": "PCA tối đa hóa phương sai thô. Đổi đơn vị từ mét sang milimet làm phương sai tăng 10⁶ lần, khiến PCA tưởng nhầm cột milimet quan trọng áp đảo. Chuẩn hóa Z-score đưa mọi cột về phương sai 1 trước khi phân tích."
  },
  {
    "id": 111,
    "week": 5,
    "topic": "Dịch tâm Centering",
    "level": "thong_hieu",
    "question": "Nếu quên bước dịch tâm `X_c = X - mean` mà đem thẳng X đi chạy SVD hoặc tính XᵀX, hướng PC1 tìm được có thể sai ở đâu?",
    "options": [
      "Không có sự khác biệt nào",
      "PC1 có xu hướng hướng từ gốc tọa độ (0, 0) về phía tâm dữ liệu thay vì đi theo hướng trải rộng thật sự của đám mây điểm",
      "SVD báo lỗi ngay lập tức",
      "Tất cả trị riêng trở thành số âm"
    ],
    "answer": 1,
    "explanation": "Chưa dịch tâm nghĩa là hình chiếu tính bình phương khoảng cách tới gốc (0, 0) thay vì quanh trung bình μ, tương tự đặt con cá ra rìa khung ảnh thay vì vào tâm trước khi xoay góc chụp."
  },
  {
    "id": 112,
    "week": 5,
    "topic": "eigh vs eig trong PCA",
    "level": "thong_hieu",
    "question": "Vì sao khi giải bài toán trị riêng của ma trận hiệp phương sai C nên dùng `np.linalg.eigh(C)` thay cho `np.linalg.eig(C)`?",
    "options": [
      "Vì C luôn là ma trận đối xứng thực nên `eigh` đảm bảo trị riêng và vector riêng thực hoàn toàn, không dính phần ảo `0j` và chạy ổn định hơn `eig`",
      "Vì `eig` không dùng được cho ma trận vuông",
      "Vì `eigh` không cần tính C",
      "Vì `eig` chỉ tìm được 1 vector riêng"
    ],
    "answer": 0,
    "explanation": "Do sai số dấu phẩy động, `eig(C)` có thể trả về kiểu `complex128` kèm `+0j` và không sắp xếp thứ tự. `eigh` tận dụng tính đối xứng của C để trả về nghiệm thực, trực chuẩn và đã sắp tăng dần."
  },
  {
    "id": 113,
    "week": 5,
    "topic": "Chống Data Leakage trong PCA",
    "level": "thong_hieu",
    "question": "Trong bài tập phân loại âm thanh Parkinson 754 chiều (Tuần 5), cách nào sau đây ĐÚNG quy trình chống rò rỉ dữ liệu (Data Leakage)?",
    "options": [
      "Chạy chuẩn hóa và PCA trên toàn bộ dữ liệu trước rồi mới chia train/test",
      "Chia tập Train/Test trước, chỉ fit chuẩn hóa và fit PCA trên X_train, sau đó chỉ gọi transform trên X_test",
      "Fit một PCA trên Train và fit một PCA khác độc lập trên Test",
      "Chỉ chạy PCA trên Test"
    ],
    "answer": 1,
    "explanation": "Nếu fit PCA trên cả tập dữ liệu trước khi chia, hệ trục chiếu đã học từ thông tin của tập test khiến kết quả đánh giá bị lạc quan giả tạo. Tập test chỉ được phép đi qua `transform` với tham số của tập train."
  },
  {
    "id": 114,
    "week": 5,
    "topic": "Sai số tái tạo",
    "level": "thong_hieu",
    "question": "Khi giữ lại k < d thành phần chính rồi tái tạo lại X_hat từ Z, độ lớn sai số bình phương tái tạo có liên hệ gì với các trị riêng λ_{k+1}, ..., λ_d bị bỏ đi?",
    "options": [
      "Bằng tổng các trị riêng lớn nhất λ_1 + ... + λ_k",
      "Không phụ thuộc vào k",
      "Luôn bằng 1.0 với mọi k",
      "Tỷ lệ trực tiếp với tổng phương sai của (d - k) thành phần chính bị bỏ đi; nếu giữ đủ k = d chiều và toàn bộ trị riêng > 0 thì tái tạo khôi phục chính xác (sai số bằng 0)"
    ],
    "answer": 3,
    "explanation": "Mỗi thành phần bỏ đi làm mất đúng phần phương sai tương ứng với trị riêng của nó. Vì W_d là ma trận trực giao (W_dᵀ W_d = I_d), giữ đủ k = d chiều sẽ tái tạo lại nguyên vẹn X (sai số ≈ 0)."
  },
  {
    "id": 115,
    "week": 5,
    "topic": "svd trong thực hành",
    "level": "thong_hieu",
    "question": "Khi chạy `U, S, Vt = np.linalg.svd(X_c, full_matrices=False)` với X_c có 150 hàng và 4 cột, các hàng của `Vt` (shape (4, 4)) đã sẵn sàng làm gì mà không cần sắp xếp lại?",
    "options": [
      "Vt là nhãn dự đoán y",
      "Cần đảo ngược `[::-1]` như `eigh`",
      "Các hàng của Vt chính là các thành phần chính đã được sắp sẵn theo chiều GIẢM DẦN của trị riêng",
      "Phải chuyển vị Vt trước khi so với `components` shape (k, d)"
    ],
    "answer": 2,
    "explanation": "Theo chuẩn NumPy, `np.linalg.svd` luôn trả về vector kỳ dị S theo thứ tự giảm dần, nên các hàng đầu tiên của `Vt` (tức `Vt[:k]`) chính là k thành phần chính quan trọng nhất."
  },
  {
    "id": 116,
    "week": 5,
    "topic": "PCA trên 4 điểm 2D",
    "level": "van_dung_thap",
    "question": "Cho 4 điểm 2D: (-2, -2), (-1, -1), (1, 1), (2, 2). Ma trận hiệp phương sai mẫu C = (1 / (4 - 1)) · X_cᵀ X_c là ma trận nào?",
    "options": [
      "[[10/4, 10/4], [10/4, 10/4]]",
      "[[10/3, 10/3], [10/3, 10/3]]",
      "[[20/3, 0], [0, 0]]",
      "[[1, 0], [0, 1]]"
    ],
    "answer": 1,
    "explanation": "Trung bình bằng [0, 0]. Tổng x₁² = 4+1+1+4 = 10, tổng x₁x₂ = 10, tổng x₂² = 10. Chia cho N - 1 = 3 được C = [[10/3, 10/3], [10/3, 10/3]]."
  },
  {
    "id": 117,
    "week": 5,
    "topic": "Trị riêng và EVR trên 4 điểm 2D",
    "level": "van_dung_thap",
    "question": "Tiếp tục ma trận C = [[10/3, 10/3], [10/3, 10/3]] ở câu 116, hai trị riêng (λ₁, λ₂) và tỷ lệ phương sai EVR của chúng là gì?",
    "options": [
      "λ₁ = 10/3, λ₂ = 10/3; EVR = [0.5, 0.5]",
      "λ₁ = 20/3, λ₂ = 0; EVR = [1.0, 0.0]",
      "λ₁ = 20/3, λ₂ = 10/3; EVR = [0.67, 0.33]",
      "λ₁ = 40/3, λ₂ = 0; EVR = [1.0, 0.0]"
    ],
    "answer": 1,
    "explanation": "Tổng vết tr(C) = 20/3 = λ₁ + λ₂ và định thức det(C) = 0 = λ₁·λ₂, nên λ₁ = 20/3 và λ₂ = 0. Tất cả 4 điểm nằm thẳng trên đường y = x nên PC1 giữ 100% (EVR₁ = 1.0)."
  },
  {
    "id": 118,
    "week": 5,
    "topic": "SVD sang Trị riêng",
    "level": "van_dung_thap",
    "question": "Nếu tập huấn luyện có N = 26 mẫu và kết quả SVD cho giá trị kỳ dị đầu tiên S₁ = 10.0, trị riêng λ₁ tương ứng bằng bao nhiêu?",
    "options": [
      "10.0",
      "0.4",
      "25.0",
      "4.0"
    ],
    "answer": 3,
    "explanation": "λ₁ = S₁² / (N - 1) = 10² / (26 - 1) = 100 / 25 = 4.0."
  },
  {
    "id": 119,
    "week": 5,
    "topic": "Chọn số chiều k",
    "level": "van_dung_thap",
    "question": "Cho mảng EVR = [0.50, 0.25, 0.15, 0.10]. Để giữ lại ít nhất 80% phương sai (target_variance = 0.80), hàm `select_n_components` trả về k bằng bao nhiêu?",
    "options": [
      "1",
      "2",
      "4",
      "3"
    ],
    "answer": 3,
    "explanation": "Phương sai tích lũy cumsum = [0.50, 0.75, 0.90, 1.00]. Vị trí đầu tiên ≥ 0.80 là index 2 (tích lũy 0.90), cộng 1 thành k = 3 chiều."
  },
  {
    "id": 120,
    "week": 5,
    "topic": "Chiếu pca_transform",
    "level": "van_dung_thap",
    "question": "Một mô hình PCA có mean = [1.0, 2.0, 3.0] và 2 thành phần chính W₂ = [[1, 0, 0], [0, 0, 1]]. Chiếu điểm x = [2.0, 5.0, 1.0] qua `pca_transform` cho tọa độ Z bằng bao nhiêu?",
    "options": [
      "[1.0, -2.0]",
      "[2.0, 1.0]",
      "[-1.0, 3.0]",
      "[1.0, 3.0]"
    ],
    "answer": 0,
    "explanation": "Trước hết dịch tâm: x - mean = [2-1, 5-2, 1-3] = [1.0, 3.0, -2.0]. Chiếu lên hàng 1 [1, 0, 0] được 1.0; chiếu lên hàng 2 [0, 0, 1] được -2.0 → [1.0, -2.0]."
  },
  {
    "id": 121,
    "week": 5,
    "topic": "Khôi phục pca_inverse_transform",
    "level": "van_dung_thap",
    "question": "Dùng lại mô hình PCA ở câu 120 (mean = [1.0, 2.0, 3.0], W₂ = [[1, 0, 0], [0, 0, 1]]), khi khôi phục ngược điểm Z = [1.0, -2.0] về 3D ta nhận được vector nào?",
    "options": [
      "[2.0, 5.0, 1.0]",
      "[1.0, 2.0, -2.0]",
      "[2.0, 2.0, 1.0]",
      "[1.0, 0.0, -2.0]"
    ],
    "answer": 2,
    "explanation": "Z @ W₂ + mean = 1.0×[1,0,0] + (-2.0)×[0,0,1] + [1, 2, 3] = [1, 0, -2] + [1, 2, 3] = [2.0, 2.0, 1.0]. Chú ý thành phần trục 2 bị bỏ nên tọa độ thứ 2 trở về mức trung bình 2.0."
  },
  {
    "id": 122,
    "week": 5,
    "topic": "Chỉ số hits + 1",
    "level": "van_dung_thap",
    "question": "Với mảng EVR = [0.50, 0.25, 0.15, 0.10] và target_variance = 0.75, kết quả của `select_n_components` là bao nhiêu?",
    "options": [
      "1",
      "4",
      "3",
      "2"
    ],
    "answer": 3,
    "explanation": "cumsum = [0.50, 0.75, 0.90, 1.00]. Tại index 1, giá trị tích lũy bằng đúng 0.75 (thỏa mãn >= target_variance), nên k = 1 + 1 = 2."
  },
  {
    "id": 123,
    "week": 5,
    "topic": "Vết ma trận và Tổng phương sai",
    "level": "van_dung_cao",
    "question": "Dữ liệu iris.csv sau khi chuẩn hóa Z-score (mỗi trong 4 cột có độ lệch chuẩn bằng 1, N = 150) được tính ma trận hiệp phương sai C = (1/149) X_cᵀ X_c. Tổng của cả 4 trị riêng λ₁ + λ₂ + λ₃ + λ₄ xấp xỉ giá trị nào?",
    "options": [
      "1.0",
      "150.0",
      "4.0 (chính xác là 4 × 150 / 149 ≈ 4.027)",
      "0.95"
    ],
    "answer": 2,
    "explanation": "Tổng các trị riêng của ma trận C bằng tổng các phần tử đường chéo chính tr(C), tức tổng phương sai của 4 cột. Khi chuẩn hóa Z-score bằng `np.std` (chia N = 150), mỗi phần tử đường chéo là 150/149 nên tổng là 4 × 150/149 ≈ 4.027."
  },
  {
    "id": 124,
    "week": 5,
    "topic": "Khôi phục dữ liệu thẳng hàng",
    "level": "van_dung_cao",
    "question": "Cho 4 điểm ở câu 116: (-2, -2), (-1, -1), (1, 1), (2, 2) chiếu xuống 1D theo vector đơn vị u₁ = [1/√2, 1/√2] rồi khôi phục ngược lại 2D. Điểm nào bị sai khác so với ban đầu?",
    "options": [
      "Chỉ hai điểm (-1, -1) và (1, 1) giữ nguyên",
      "Cả 4 điểm đều lệch một nửa",
      "Không điểm nào bị sai khác, cả 4 điểm khôi phục nguyên vẹn 100% vì λ₂ = 0",
      "Tất cả đều biến thành [0, 0]"
    ],
    "answer": 2,
    "explanation": "Vì trị riêng thứ hai λ₂ = 0, dữ liệu gốc không có bất kỳ độ trải nào theo hướng vuông góc PC2. Do đó giảm từ 2D xuống 1D không làm mất mẩu thông tin nào và phép khôi phục trả lại đúng nguyên bản."
  },
  {
    "id": 125,
    "week": 5,
    "topic": "Đơn vị đo và PCA",
    "level": "van_dung_cao",
    "question": "Trên tập Iris chưa chuẩn hóa Z-score, 2 thành phần chính đầu giữ khoảng 97.77% phương sai, còn sau khi chuẩn hóa Z-score giữ khoảng 95.8%. Vì sao tỷ lệ phương sai giữ lại lại thay đổi khi chuẩn hóa?",
    "options": [
      "Vì Z-score làm mất một cột đặc trưng của Iris",
      "Vì SVD chỉ chạy chính xác trên dữ liệu chưa chuẩn hóa",
      "Vì PCA dùng nhãn y khi chuẩn hóa",
      "Vì chưa chuẩn hóa thì các cột dài lớn (như chiều dài cánh, đài hoa) chiếm phương sai gốc áp đảo; khi đưa tất cả về đơn vị chuẩn hóa ngang hàng thì đóng góp của cột rộng đài nhỏ hơn được tính công bằng hơn"
    ],
    "answer": 3,
    "explanation": "Chưa chuẩn hóa, cột có biên độ dao động rộng hơn tự nhiên kéo nhiều phương sai vào PC1 và PC2 hơn. Sau Z-score, cả 4 chiều đều có phương sai ≈ 1 ngang nhau nên phương sai phân bổ đồng đều hơn giữa các thành phần."
  },
  {
    "id": 126,
    "week": 6,
    "topic": "Bản chất LDA",
    "level": "nhan_biet",
    "question": "So với PCA, LDA (Linear Discriminant Analysis) khác biệt căn bản ở đặc điểm nào?",
    "options": [
      "LDA là giảm chiều có giám sát (sử dụng cả X và nhãn y)",
      "LDA không cần nhãn y",
      "LDA luôn giữ số chiều đúng bằng số cột d ban đầu",
      "LDA chỉ dùng cho bài toán hồi quy liên tục"
    ],
    "answer": 0,
    "explanation": "LDA tận dụng nhãn lớp y để tìm các trục phân tách tốt nhất giữa các lớp thay vì chỉ nhìn phương sai tổng thể như PCA."
  },
  {
    "id": 127,
    "week": 6,
    "topic": "Mục tiêu Fisher",
    "level": "nhan_biet",
    "question": "LDA tìm các trục chiếu w sao cho đạt đồng thời hai mục tiêu nào?",
    "options": [
      "Tâm các lớp gần nhau và phương sai trong từng lớp lớn nhất",
      "Khoảng cách giữa tâm các lớp (liên lớp) lớn nhất và độ phân tán bên trong mỗi lớp (nội lớp) nhỏ nhất",
      "Tổng trị tuyệt đối các trọng số bằng 0",
      "Chỉ giữ các cột có trung bình bằng 0"
    ],
    "answer": 1,
    "explanation": "Giống phân nhóm trong hội trường: các đội ngồi càng tách xa nhau (S_B lớn) và thành viên trong mỗi đội ngồi càng co cụm gọn (S_W nhỏ) thì càng dễ phân biệt các lớp."
  },
  {
    "id": 128,
    "week": 6,
    "topic": "Ma trận phân tán S_W",
    "level": "nhan_biet",
    "question": "Ma trận phân tán nội lớp S_W (shape (d, d)) được định nghĩa bởi công thức nào?",
    "options": [
      "S_W = Xᵀ X",
      "S_W = ∑_{c} N_c (μ_c - μ)(μ_c - μ)ᵀ",
      "S_W = ∑_{c} (X_c - μ_c)ᵀ (X_c - μ_c)",
      "S_W = (X - μ)(X - μ)ᵀ"
    ],
    "answer": 2,
    "explanation": "Với từng lớp c, ta trừ tâm riêng μ_c của chính lớp đó rồi cộng dồn (X_c - μ_c)ᵀ (X_c - μ_c) để đo độ phân tán nội tại bên trong mỗi lớp."
  },
  {
    "id": 129,
    "week": 6,
    "topic": "Ma trận phân tán S_B",
    "level": "nhan_biet",
    "question": "Công thức ma trận phân tán liên lớp S_B cho C lớp (với μ_c là trung bình lớp c, μ là trung bình toàn cục và N_c là số mẫu lớp c) là gì?",
    "options": [
      "S_B = ∑_{c} (μ_c - μ)(μ_c - μ)ᵀ",
      "S_B = μ · μᵀ",
      "S_B = ∑_{c} (X_c - μ_c)ᵀ (X_c - μ_c)",
      "S_B = ∑_{c} N_c (μ_c - μ)(μ_c - μ)ᵀ"
    ],
    "answer": 3,
    "explanation": "Trong S_B có hệ số trọng số N_c nhân với tích ngoài outer(μ_c - μ, μ_c - μ) để lớp có nhiều mẫu đóng góp tỷ lệ tương xứng vào độ tách giữa tâm các lớp."
  },
  {
    "id": 130,
    "week": 6,
    "topic": "Giới hạn số chiều LDA",
    "level": "nhan_biet",
    "question": "Với dữ liệu có d đặc trưng và C lớp, số chiều đầu ra tối đa hợp lệ của LDA là bao nhiêu?",
    "options": [
      "min(d, C - 1)",
      "C",
      "d",
      "C + 1"
    ],
    "answer": 0,
    "explanation": "Vì hạng của ma trận S_B tối đa bằng C - 1, nên chỉ có tối đa min(d, C - 1) trục phân tách có trị riêng dương. Với 2 lớp tối đa là 1D, với Iris 3 lớp tối đa là 2D."
  },
  {
    "id": 131,
    "week": 6,
    "topic": "Nghiệm đóng 2 lớp",
    "level": "nhan_biet",
    "question": "Trong bài toán đúng 2 lớp (C = 2), hướng chiếu tối ưu w* của LDA có nghiệm đóng tỷ lệ với biểu thức nào?",
    "options": [
      "S_W⁻¹ (μ₂ - μ₁)",
      "S_B⁻¹ (μ₂ + μ₁)",
      "μ₂ - μ₁",
      "S_W (μ₂ - μ₁)"
    ],
    "answer": 0,
    "explanation": "Với 2 lớp, S_B w luôn cùng phương với (μ₂ - μ₁), nên từ S_B w = λ S_W w suy ra ngay w* tỷ lệ với S_W⁻¹ (μ₂ - μ₁) mà không cần giải trị riêng."
  },
  {
    "id": 132,
    "week": 6,
    "topic": "Chiếu lda_transform",
    "level": "nhan_biet",
    "question": "Theo quy ước cài đặt trong bài thực hành Ngày 6, phép chiếu `lda_transform(X, W)` được tính bằng công thức nào?",
    "options": [
      "(X @ W) + mean",
      "(X - mean) @ W.T",
      "W @ X",
      "X @ W"
    ],
    "answer": 3,
    "explanation": "Ma trận chiếu W trả về từ `lda_fit` có shape (d, k) nên `lda_transform` thực hiện trực tiếp X @ W cho ra shape (N, k) (không trừ mean hay chuyển vị W như pca_transform)."
  },
  {
    "id": 133,
    "week": 6,
    "topic": "Tỷ số Fisher 1D",
    "level": "nhan_biet",
    "question": "Khi chiếu dữ liệu 2 lớp thành vector 1 chiều z_1d, tỷ số Fisher 1D được tính bằng công thức nào?",
    "options": [
      "(μ₁ + μ₂)² / (σ₁² - σ₂²)",
      "(σ₁² + σ₂²) / (μ₁ - μ₂)²",
      "|μ₁ - μ₂| / (σ₁ + σ₂)",
      "(μ₁ - μ₂)² / (σ₁² + σ₂²)"
    ],
    "answer": 3,
    "explanation": "Tử số (μ₁ - μ₂)² đo khoảng cách giữa hai tâm sau chiếu, mẫu số (σ₁² + σ₂²) đo tổng phương sai nội lớp; tỷ số càng lớn chứng tỏ hai lớp tách càng xa và gọn."
  },
  {
    "id": 134,
    "week": 6,
    "topic": "PCA vs LDA trên 2 dải song song",
    "level": "thong_hieu",
    "question": "Giả sử hai lớp dữ liệu 2D tạo thành hai dải dài song song nằm ngang (trải rộng dọc trục x nhưng tách biệt nhau theo trục y). Khi giảm xuống 1D, PCA và LDA chọn trục nào?",
    "options": [
      "Cả PCA và LDA đều chiếu lên trục x",
      "PCA chọn trục y còn LDA chọn trục x",
      "PCA chọn trục x (phương sai tổng thể lớn nhất → hai lớp chồng đè lên nhau), còn LDA chọn trục y (tách sạch hai lớp)",
      "Cả hai đều chiếu lên trục y"
    ],
    "answer": 2,
    "explanation": "PCA không nhìn nhãn nên chiếu theo chiều dài trục x, gộp cả hai dải đè khít vào nhau. LDA biết nhãn lớp nên chọn hướng vuông góc (trục y) giúp tỷ số Fisher J_LDA cao vượt trội J_PCA."
  },
  {
    "id": 135,
    "week": 6,
    "topic": "Vì sao hạng S_B ≤ C - 1",
    "level": "thong_hieu",
    "question": "Về mặt đại số và trực quan, vì sao hạng của S_B (và số chiều chiếu LDA tối đa) không bao giờ vượt quá C - 1?",
    "options": [
      "Vì có 1 lớp luôn bị xóa đi",
      "Vì S_W chỉ có kích thước (C - 1) × (C - 1)",
      "Vì NumPy giới hạn kích thước mảng",
      "Vì tổng có trọng số ∑_{c=1}^C N_c (μ_c - μ) = 0 nên trong C vector tâm lệch chỉ có tối đa C - 1 vector độc lập tuyến tính (2 tâm tạo 1 đường thẳng, 3 tâm tạo tối đa 1 mặt phẳng)"
    ],
    "answer": 3,
    "explanation": "Vector thứ C luôn biểu diễn được theo C - 1 vector còn lại qua ràng buộc ∑ N_c(μ_c - μ) = 0. Do đó không gian sinh bởi tâm của C lớp có số chiều tối đa C - 1."
  },
  {
    "id": 136,
    "week": 6,
    "topic": "Chính quy hóa S_W",
    "level": "thong_hieu",
    "question": "Vì sao trong `lda_fit` ta giải `(S_W + reg * I)⁻¹ S_B` (với reg = 10⁻⁶) thay vì lấy thẳng `inv(S_W) @ S_B`?",
    "options": [
      "Để biến S_W thành ma trận đối xứng hơn",
      "Để tăng số chiều đầu ra vượt quá C - 1",
      "Để tránh lỗi Singular matrix (S_W không khả nghịch) khi số chiều d lớn hơn số mẫu N hoặc khi có đặc trưng tương quan tuyến tính / phương sai bằng 0",
      "Để thay thế hoàn toàn ma trận S_B"
    ],
    "answer": 2,
    "explanation": "Nếu d > N hoặc tồn tại cột phụ thuộc tuyến tính hay một lớp chỉ có giá trị hằng, ma trận S_W có trị riêng bằng 0 và không nghịch đảo được. Cộng reg * I vào đường chéo đảm bảo khả nghịch an toàn."
  },
  {
    "id": 137,
    "week": 6,
    "topic": "eig vs eigh trong LDA",
    "level": "thong_hieu",
    "question": "Khác với ma trận hiệp phương sai C ở Tuần 5 dùng `eigh`, vì sao ở LDA khi giải bài toán trị riêng cho `inv(S_W + reg*I) @ S_B` ta phải dùng `np.linalg.eig` rồi lấy `.real` và tự sắp xếp?",
    "options": [
      "Vì S_B là ma trận tam giác trên",
      "Vì `eigh` không hỗ trợ mảng float64",
      "Vì `eig` luôn trả về kết quả đã chuẩn hóa L₂",
      "Vì tích của hai ma trận đối xứng (S_W⁻¹ và S_B) nói chung KHÔNG còn là ma trận đối xứng nữa nên `eigh` cho kết quả sai, phải dùng `eig` cho ma trận tổng quát"
    ],
    "answer": 3,
    "explanation": "Tích AB của hai ma trận đối xứng A và B chỉ đối xứng khi AB = BA. Ma trận S_W⁻¹ S_B không đối xứng, do đó phải gọi `np.linalg.eig`, lấy phần thực `.real` và tự sắp xếp `np.argsort(eigvals)[::-1]`."
  },
  {
    "id": 138,
    "week": 6,
    "topic": "Lỗi np.outer trong NumPy",
    "level": "thong_hieu",
    "question": "Khi viết `compute_scatter_between`, biến `diff = class_means[i] - overall_mean` là mảng 1D shape (d,). Nếu viết nhầm `diff @ diff.T` thay cho `np.outer(diff, diff)`, chuyện gì xảy ra?",
    "options": [
      "Vẫn ra ma trận (d, d) như nhau",
      "Trên mảng 1D trong NumPy, `diff.T` vẫn là (d,) nên `diff @ diff.T` trả về 1 con số vô hướng (dot product) thay vì ma trận (d, d)",
      "Trả về vector shape (d, 1)",
      "Báo lỗi SyntaxError"
    ],
    "answer": 1,
    "explanation": "Trong NumPy, chuyển vị `.T` không làm gì với mảng 1 chiều! Phép `@` giữa hai mảng (d,) luôn là tích vô hướng ra 1 số. Muốn tạo ma trận (d, d) phải dùng `np.outer(diff, diff)` hoặc reshape (d, 1) @ (1, d)."
  },
  {
    "id": 139,
    "week": 6,
    "topic": "Chuẩn hóa cột W",
    "level": "thong_hieu",
    "question": "Tại sao trong `lda_fit` ta chia mỗi cột j của ma trận chiếu W cho chuẩn L₂ `np.linalg.norm(W[:, j])`?",
    "options": [
      "Để xóa bớt các cột có trị riêng lớn",
      "Để làm trị riêng bằng 1.0",
      "Để giữ cố định tỷ lệ phóng đại trục chiếu (vector đơn vị độ dài 1.0), giúp kết quả so sánh chuẩn hóa và đồng nhất giữa các thuật toán",
      "Vì chuẩn bằng 1 giúp S_W trở thành ma trận đơn vị"
    ],
    "answer": 2,
    "explanation": "Nếu w là vector riêng thì mọi bội k·w (k ≠ 0) cũng là vector riêng. Chuẩn hóa từng cột của W về độ dài bằng 1.0 cố định thang đo của không gian mới sau khi chiếu."
  },
  {
    "id": 140,
    "week": 6,
    "topic": "So sánh PCA vs LDA",
    "level": "thong_hieu",
    "question": "Phát biểu nào sau đây tóm tắt đúng sự khác biệt giữa PCA và LDA?",
    "options": [
      "PCA có giám sát và giới hạn tối đa C-1 chiều; LDA không giám sát và không giới hạn C-1",
      "LDA chỉ hoạt động khi dữ liệu không có nhãn",
      "PCA dùng `eig` còn LDA dùng `eigh`",
      "PCA không giám sát, tìm hướng trực giao tối đa hóa phương sai tổng (tối đa d chiều); LDA có giám sát, tìm hướng tối đa hóa phân tách lớp (tối đa min(d, C-1) chiều)"
    ],
    "answer": 3,
    "explanation": "PCA tối đa hóa phương sai không dùng nhãn (tối đa d trục trực chuẩn); LDA tối đa hóa J(w) = wᵀS_Bw / wᵀS_Ww dùng nhãn (tối đa min(d, C - 1) trục và các cột W không nhất thiết trực giao với nhau)."
  },
  {
    "id": 141,
    "week": 6,
    "topic": "Tính compute_class_means",
    "level": "van_dung_thap",
    "question": "Cho X = [[0, 2], [2, 4], [10, 0], [12, 2]] và nhãn y = ['A', 'A', 'B', 'B']. Vector trung bình toàn cục và trung bình từng lớp lần lượt là gì?",
    "options": [
      "overall = [1, 3], mean_A = [6, 2], mean_B = [11, 1]",
      "overall = [5, 2], mean_A = [2, 3], mean_B = [10, 1]",
      "overall = [6, 2], mean_A = [11, 1], mean_B = [1, 3]",
      "overall = [6, 2], mean_A = [1, 3], mean_B = [11, 1]"
    ],
    "answer": 3,
    "explanation": "mean_A = ([0,2]+[2,4])/2 = [1, 3]; mean_B = ([10,0]+[12,2])/2 = [11, 1]; overall = ([1,3]+[11,1])/2 = [6, 2]."
  },
  {
    "id": 142,
    "week": 6,
    "topic": "Tính S_W",
    "level": "van_dung_thap",
    "question": "Cho lớp 0 gồm (0, 0), (2, 0) và lớp 1 gồm (10, 2), (10, 4). Ma trận phân tán nội lớp S_W bằng bao nhiêu?",
    "options": [
      "[[1, 0], [0, 1]]",
      "[[4, 0], [0, 4]]",
      "[[2, 0], [0, 2]]",
      "[[0, 2], [2, 0]]"
    ],
    "answer": 2,
    "explanation": "Lớp 0 có μ₀=[1,0] nên dịch tâm thành [-1,0], [1,0] → S_W0 = [[2,0],[0,0]]. Lớp 1 có μ₁=[10,3] nên dịch tâm thành [0,-1], [0,1] → S_W1 = [[0,0],[0,2]]. Tổng S_W = [[2, 0], [0, 2]]."
  },
  {
    "id": 143,
    "week": 6,
    "topic": "Tính S_B",
    "level": "van_dung_thap",
    "question": "Cho lớp 0 gồm (0, 0), (2, 0) (N₀ = 2) và lớp 1 gồm (4, 0), (6, 0) (N₁ = 2). Ma trận phân tán liên lớp S_B là ma trận nào?",
    "options": [
      "[[4, 0], [0, 0]]",
      "[[8, 0], [0, 0]]",
      "[[16, 0], [0, 0]]",
      "[[16, 4], [4, 0]]"
    ],
    "answer": 2,
    "explanation": "μ₀ = [1, 0], μ₁ = [5, 0], μ = [3, 0]. Với mỗi lớp, diff = ±[2, 0] có outer = [[4,0],[0,0]]. Nhân N_c = 2 cho mỗi lớp rồi cộng lại: 2×4 + 2×4 = 16 ở vị trí (0, 0)."
  },
  {
    "id": 144,
    "week": 6,
    "topic": "Giới hạn chiều trên tập Iris",
    "level": "van_dung_thap",
    "question": "Tập dữ liệu iris.csv có d = 4 đặc trưng và C = 3 loài hoa. Nếu gọi `lda_fit(X, y, n_components=3)`, hàm đúng yêu cầu phải làm gì?",
    "options": [
      "Báo lỗi ValueError vì số chiều tối đa của LDA chỉ là min(4, 3 - 1) = 2",
      "Trả về ma trận W có shape (4, 3)",
      "Tự động cắt về 1 chiều",
      "Báo lỗi ở câu lệnh S_B"
    ],
    "answer": 0,
    "explanation": "Với 3 lớp hoa, chỉ có tối đa C - 1 = 2 chiều phân tách có nghĩa. Theo đặc tả của hàm `lda_fit`, nếu người dùng yêu cầu n_components > min(d, C - 1) phải raise ValueError."
  },
  {
    "id": 145,
    "week": 6,
    "topic": "Chiếu lda_transform",
    "level": "van_dung_thap",
    "question": "Cho X = [[1, 2, 3], [4, 0, -1]] và ma trận chiếu W = [[1, 0], [0, 2], [1, -1]]. Kết quả của `lda_transform(X, W)` là ma trận nào?",
    "options": [
      "[[6, 1], [3, 1]]",
      "[[4, 7], [3, -1]]",
      "[[4, 1], [3, 1]]",
      "[[4, 1], [5, -1]]"
    ],
    "answer": 2,
    "explanation": "Hàng 1: [1×1 + 2×0 + 3×1, 1×0 + 2×2 + 3×(-1)] = [4, 1]. Hàng 2: [4×1 + 0 + (-1)×1, 4×0 + 0 + (-1)×(-1)] = [3, 1]."
  },
  {
    "id": 146,
    "week": 6,
    "topic": "Tỷ số Fisher 1D",
    "level": "van_dung_thap",
    "question": "Sau khi chiếu 4 điểm xuống trục 1D được z = [0.0, 2.0, 10.0, 12.0] tương ứng nhãn y = [0, 0, 1, 1]. Tỷ số Fisher 1D bằng bao nhiêu (dùng phương sai `ddof=0`)?",
    "options": [
      "25.0",
      "100.0",
      "50.0",
      "10.0"
    ],
    "answer": 2,
    "explanation": "Nhóm 0 có μ₀ = 1, σ₀² = 1; nhóm 1 có μ₁ = 11, σ₁² = 1. Do đó J = (1 - 11)² / (1 + 1) = 100 / 2 = 50.0."
  },
  {
    "id": 147,
    "week": 6,
    "topic": "LDA trên dữ liệu thẳng đứng",
    "level": "van_dung_thap",
    "question": "Cho 4 điểm: lớp 0 ở (0, 0) và (0, 2); lớp 1 ở (4, 0) và (4, 2). Nếu chiếu xuống 1 chiều bằng LDA, trục chiếu đơn vị mà LDA chọn là vector nào?",
    "options": [
      "[0, 1]ᵀ (trục tung)",
      "[1/√2, 1/√2]ᵀ",
      "[1, 0]ᵀ (trục hoành)",
      "Không có trục nào vì hai lớp trùng nhau"
    ],
    "answer": 2,
    "explanation": "Hai lớp tách nhau dọc trục hoành (x = 0 và x = 4) nhưng có phương sai nội lớp theo trục hoành bằng 0, nên S_B chỉ khác 0 ở vị trí (0, 0). LDA chọn thẳng trục hoành [1, 0]ᵀ để tách tuyệt đối hai lớp."
  },
  {
    "id": 148,
    "week": 6,
    "topic": "Bài toán 2 lớp nhiều chiều",
    "level": "van_dung_cao",
    "question": "Một bài toán có d = 500 đặc trưng nhưng chỉ có C = 2 lớp (và N = 1000 mẫu). Số chiều tối đa sau khi chiếu qua LDA là bao nhiêu, và nếu dùng PCA thì giữ được tối đa bao nhiêu chiều?",
    "options": [
      "LDA tối đa 1 chiều (vì C - 1 = 1); PCA tối đa 500 chiều (min(N, d))",
      "LDA tối đa 2 chiều; PCA tối đa 500 chiều",
      "Cả hai đều tối đa 500 chiều",
      "LDA tối đa 500 chiều; PCA tối đa 1 chiều"
    ],
    "answer": 0,
    "explanation": "LDA bị chặn bởi min(d, C - 1) = min(500, 1) = 1 chiều duy nhất. Còn PCA chỉ chiếu theo phương sai không bị ràng buộc số lớp nên lấy được tới min(N, d) = 500 chiều."
  },
  {
    "id": 149,
    "week": 6,
    "topic": "Trị riêng Fisher bằng 0",
    "level": "van_dung_cao",
    "question": "Cho một ma trận (S_W + εI)⁻¹ S_B kích thước 10 × 10 từ bài toán có 4 lớp dữ liệu. Nếu xếp giảm dần 10 trị riêng của ma trận này, ta kỳ vọng từ trị riêng thứ mấy trở đi sẽ xấp xỉ bằng 0?",
    "options": [
      "Từ trị riêng thứ 2 trở đi",
      "Chỉ duy nhất trị riêng cuối cùng bằng 0",
      "Từ trị riêng thứ 4 trở đi (chỉ số 3..9 vì chỉ có tối đa C - 1 = 3 trị riêng dương)",
      "Không có trị riêng nào bằng 0"
    ],
    "answer": 2,
    "explanation": "Do rank(S_B) ≤ C - 1 = 3, hạng của tích (S_W + εI)⁻¹ S_B cũng không vượt quá 3, nên chỉ có tối đa 3 trị riêng dương ứng với 3 trục LDA hợp lệ; 7 trị riêng còn lại bằng 0 (hoặc sai số số học ~0)."
  },
  {
    "id": 150,
    "week": 6,
    "topic": "Biến đổi Fisher 1D với trường hợp suy biến",
    "level": "van_dung_cao",
    "question": "Khi kiểm tra `fisher_ratio_2class(z_1d, y)`: nếu mọi điểm lớp 0 đều trùng tại z = 2.0 (σ₀² = 0) và mọi điểm lớp 1 đều trùng tại z = 5.0 (σ₁² = 0), giá trị lý tưởng (quy ước trong bài tập) của tỷ số Fisher là gì?",
    "options": [
      "0.0",
      "9.0",
      "float('inf') (vì tử số dương = 9 > 0 còn mẫu số σ₀² + σ₁² = 0, tách biệt hoàn toàn không chút phân tán nội lớp)",
      "-1.0"
    ],
    "answer": 2,
    "explanation": "Khi tử số (μ₁ - μ₂)² > 0 mà mẫu số phương sai nội lớp bằng 0 (hai lớp gom thành hai điểm tách rời tuyệt đối), tỷ số phân tách tiến ra +∞ (`float('inf')`). Chỉ khi cả tử và mẫu đều bằng 0 mới trả về 0.0."
  }
);
