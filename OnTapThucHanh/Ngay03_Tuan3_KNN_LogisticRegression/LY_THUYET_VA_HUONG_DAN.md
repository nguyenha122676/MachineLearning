# Ngày 3 (Tuần 3): K-NN phân loại và Hồi quy Logistic (Binary Logistic Regression)

Tài liệu gốc trong workspace gồm [thuchanh_bai3_logistic_reg.pdf](file:///d:/MachineLearning/Week3/thuchanh_bai3_logistic_reg.pdf), [Admission_Predict.csv](file:///d:/MachineLearning/Week3/Admission_Predict.csv), [banking.csv](file:///d:/MachineLearning/Week3/banking.csv) và [framingham.csv](file:///d:/MachineLearning/Week3/framingham.csv). Ngày hôm nay chuyển từ bài toán dự đoán số thực sang phân loại nhị phân (đầu ra $y \in \{0, 1\}$), nắm toàn bộ công thức Sigmoid, Binary Cross-Entropy, Gradient Descent và tự cài đặt bằng NumPy thuần.

## Lịch học 4 đến 5 tiếng

| Chặng | Thời gian | Nội dung thực hiện |
|---|---|---|
| Chặng 1 | 60 phút | Đọc Phần 1, 2, 3: K-NN phân loại, chuẩn hóa không rò rỉ dữ liệu, hàm Logit và Sigmoid. |
| Chặng 2 | 60 phút | Đọc Phần 4 và tự nhẩm ví dụ 2 điểm trong Phần 5 để thuộc quy trình biến đổi đạo hàm Cross-Entropy. |
| Chặng 3 | 150 phút | Mở [bai_tap_thuc_hanh.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay03_Tuan3_KNN_LogisticRegression/bai_tap_thuc_hanh.py), hoàn thành 6 hàm `# TODO` và chạy kiểm tra đạt 10.0 / 10.0. |
| Chặng 4 | 30 phút | So sánh với [dap_an_tham_khao.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay03_Tuan3_KNN_LogisticRegression/dap_an_tham_khao.py) và tự trả lời 5 câu hỏi cuối bài. |

## Hiểu nhanh qua chuyện đời thường

Trước khi chọn một bộ phim mới ra rạp, bạn hỏi 5 người bạn có gu xem phim giống mình nhất xem phim đó hay hay dở, rồi chốt theo phe đông hơn. Đó là K-NN phân loại; người ta hay chọn số người lẻ (3, 5, 7) để khỏi rơi vào cảnh hòa phiếu 2 khen và 2 chê.

Khi xét hồ sơ xin học bổng dựa trên hai cột có thang điểm lệch nhau như điểm TOEIC thang 990 và GPA thang 4.0, nếu không đưa cả hai về cùng một thước đo (chuẩn hóa Z-score), chênh lệch vài chục điểm TOEIC sẽ che lấp hoàn toàn sự khác biệt giữa GPA 3.9 và 3.2. Sau khi chuẩn hóa, Logistic Regression chấm một điểm tổng hợp rồi dùng đường cong Sigmoid đổi thành xác suất đậu từ 0% đến 100%, giúp người xét hồ sơ biết ca nào chắc đậu 92% còn ca nào đang lấp lửng ở ranh giới 50%.

## 1. K-NN cho phân loại nhị phân

Các bước tìm láng giềng giống hệt Tuần 1: tính khoảng cách Euclid từ điểm truy vấn $\mathbf{x}_q$ đến toàn bộ tập huấn luyện, rồi lấy chỉ số của $K$ mẫu gần nhất. Khác biệt nằm ở bước chốt đáp án. Thay vì lấy trung bình cộng như hồi quy, K-NN phân loại dùng biểu quyết đa số (majority voting): nhãn nào xuất hiện nhiều nhất trong $K$ hàng xóm gần nhất thì chọn nhãn đó.

Trong phân loại 2 lớp, luôn ưu tiên chọn $K$ là số lẻ ($3, 5, 7, \dots$) để tránh trường hợp hòa phiếu (ví dụ $K = 4$ có 2 nhãn `0` và 2 nhãn `1`). Khi cài đặt bằng `vals, counts = np.unique(neighbor_labels, return_counts=True)` rồi lấy `vals[np.argmax(counts)]`, nếu chẳng may hòa phiếu thì `np.argmax` trả về phần tử đầu tiên, tức là chọn nhãn nhỏ hơn một cách nhất quán.

## 2. Chuẩn hóa Z-score không rò rỉ dữ liệu

Dữ liệu thực tế thường có các cột lệch thang đo rất mạnh, như `GRE Score` (khoảng 300) và `CGPA` (khoảng 8.5) trong `Admission_Predict.csv`. Nếu không chuẩn hóa trước khi chạy Gradient Descent hoặc K-NN, cột giá trị lớn sẽ lấn át cột nhỏ và làm bước nhảy học bị lệch hướng.

Công thức chuẩn hóa Z-score cho từng cột $j$:

$$x_{i, j}^{\text{std}} = \frac{x_{i, j} - \mu_j}{\sigma_j}$$

Khi chia tập Train và Test, $\mu_j$ và $\sigma_j$ chỉ được phép tính trên `X_train`, sau đó dùng lại đúng hai con số đó để biến đổi cả `X_train` và `X_test`. Tính $\mu, \sigma$ trên toàn bộ bảng dữ liệu trước khi chia sẽ làm tập huấn luyện biết trước phân bố của tập kiểm thử (Data Leakage), giống như giáo viên lấy điểm thi cuối kỳ của khóa sau để căn lại thang điểm ôn tập ngay từ đầu kỳ. Nếu một cột trong `X_train` là hằng số ($\sigma_j = 0$), phải thay $\sigma_j$ bằng `1.0` trước khi chia để tránh kết quả `NaN`.

## 3. Từ Linear Regression đến Logistic Regression

Linear Regression $\hat{y} = \mathbf{w}^T\mathbf{x} + b$ không phù hợp để phân loại `0`/`1` vì đầu ra chạy từ $-\infty$ đến $+\infty$ (không phải xác suất) và đường thẳng rất dễ bị kéo lệch nếu có một điểm ngoại lai nằm quá xa.

Hồi quy Logistic giải quyết bằng cách coi biểu thức tuyến tính là log-odds (Logit) của xác suất $p = P(y = 1 \mid \mathbf{x})$:

$$z = \ln\left(\frac{p}{1 - p}\right) = \mathbf{w}^T \mathbf{x} + b$$

Giải phương trình trên để tìm $p$ theo $z$ cho ta hàm kích hoạt Sigmoid:

$$p = \sigma(z) = \frac{1}{1 + e^{-z}} \in (0, 1)$$

Hàm Sigmoid nhận mọi số thực $z$ và nén về khoảng $(0, 1)$. Khi $z = 0$ thì $\sigma(0) = 0.5$, đây chính là ranh giới quyết định $\mathbf{w}^T \mathbf{x} + b = 0$. Khi $p \ge 0.5$ (tức $z \ge 0$) mô hình đoán lớp `1`, ngược lại đoán lớp `0`.

Hàm Sigmoid có đạo hàm biểu diễn trực tiếp qua chính nó:

$$\sigma'(z) = \frac{e^{-z}}{(1 + e^{-z})^2} = \sigma(z)\big(1 - \sigma(z)\big)$$

Trong code NumPy, nếu $z = -1000$ thì `np.exp(1000)` bị tràn số thành `inf`. Cần chặn `z` trong đoạn `[-500.0, 500.0]` bằng `np.clip` trước khi lấy `np.exp(-z)`.

## 4. Hàm mất mát Binary Cross-Entropy và Gradient Descent

Nếu đưa hàm Sigmoid vào hàm mất mát MSE, đồ thị hàm lỗi theo $\mathbf{w}$ trở nên lồi lõm (non-convex), khiến Gradient Descent dễ mắc kẹt ở cực tiểu địa phương. Thay vào đó, từ nguyên lý hợp lý cực đại (MLE), ta tối thiểu hóa hàm Binary Cross-Entropy (Log Loss) có thể cộng thêm điều chuẩn $L_2$:

$$\mathcal{L}(\mathbf{w}, b) = -\frac{1}{N} \sum_{i=1}^{N} \Big[ y_i \ln(p_i) + (1 - y_i)\ln(1 - p_i) \Big] + \frac{\lambda}{2}\|\mathbf{w}\|_2^2$$

Trong đó $p_i = \sigma(\mathbf{w}^T\mathbf{x}_i + b)$. Hàm phạt này giống cách đánh giá người dự báo thời tiết: khi trời thực sự mưa ($y_i = 1$) mà dự báo 90% mưa thì mức phạt rất nhẹ ($-\ln(0.9) \approx 0.105$), nhưng tự tin chắc nịch chỉ 1% mưa ($p_i = 0.01$) mà trời đổ mưa thì bị phạt rất nặng ($-\ln(0.01) \approx 4.605$). Khi cài đặt, luôn chặn $p_i$ bằng `np.clip(p, 1e-15, 1.0 - 1e-15)` để tránh `np.log(0)`.

Lấy đạo hàm từng thành phần theo quy tắc dây chuyền: vì $\frac{\partial \mathcal{L}_i}{\partial p_i} = -\frac{y_i}{p_i} + \frac{1 - y_i}{1 - p_i} = \frac{p_i - y_i}{p_i(1 - p_i)}$ và $\frac{\partial p_i}{\partial z_i} = p_i(1 - p_i)$, hai thừa số $p_i(1 - p_i)$ triệt tiêu nhau hoàn toàn:

$$\frac{\partial \mathcal{L}_i}{\partial z_i} = p_i - y_i$$

Từ đó suy ra gradient theo toàn bộ $N$ mẫu cho Batch Gradient Descent:

$$\nabla_{\mathbf{w}}\mathcal{L} = \frac{1}{N} X^T (\mathbf{p} - \mathbf{y}) + \lambda \mathbf{w}, \qquad \frac{\partial \mathcal{L}}{\partial b} = \frac{1}{N} \sum_{i=1}^{N} (p_i - y_i)$$

Quy tắc cập nhật lặp với tốc độ học $\eta$ (learning rate):

$$\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla_{\mathbf{w}}\mathcal{L}, \qquad b \leftarrow b - \eta \frac{\partial \mathcal{L}}{\partial b}$$

Bạn có thể hình dung Gradient Descent như người đi bộ xuống đáy thung lũng trong sương mù dày: mỗi bước chỉ dò được độ dốc ngay dưới chân rồi bước ngược chiều dốc đi xuống; bước quá dài ($\eta$ lớn) sẽ nhảy vọt qua sườn bên kia và dao động mãi, còn bước quá nhỏ thì đi rất lâu mới tới đáy.

Lưu ý khi đối chiếu với notebook mẫu Tuần 3 ([NguyenHaiAnh_24001968_week3_logisticreg.ipynb](file:///d:/MachineLearning/Week3/NguyenHaiAnh_24001968_week3_logisticreg.ipynb)): notebook dùng SGD cho từng mẫu một với `X_bar` xếp theo cột `(d + 1, N)` và viết dấu cộng `w_new = w + eta * (yi - zi) * xi`. Bản chất hoàn toàn tương đương vì `+(yi - zi) = -(zi - yi)`. Trong bài thực hành tự chấm hôm nay, ta tách riêng `(w, b)` và dùng Batch Gradient Descent chuẩn trên toàn tập `(N, d)`.

## 5. Ví dụ tính tay 1 bước Gradient Descent

Cho 2 mẫu 1 chiều: $(x_1 = 1.0, y_1 = 0)$ và $(x_2 = 3.0, y_2 = 1)$. Khởi tạo $w = 0.0$, $b = 0.0$, $\eta = 1.0$, $\lambda = 0.0$.

1. Lan truyền xuôi: với $w = 0, b = 0$, cả hai mẫu đều cho $z_1 = z_2 = 0$, nên $p_1 = p_2 = \sigma(0) = 0.5$.
2. Sai số: $p_1 - y_1 = 0.5 - 0 = 0.5$; $p_2 - y_2 = 0.5 - 1 = -0.5$.
3. Loss ban đầu: $-\frac{1}{2}[\ln(0.5) + \ln(0.5)] = \ln(2) \approx 0.6931$.
4. Tính gradient:
   $$dW = \frac{1}{2}\big(1.0 \times 0.5 + 3.0 \times (-0.5)\big) = -0.5, \qquad db = \frac{1}{2}(0.5 - 0.5) = 0.0$$
5. Cập nhật trọng số: $w_{\text{mới}} = 0.0 - 1.0 \times (-0.5) = 0.5$, $b_{\text{mới}} = 0.0$. Kiểm tra lại tại $x_1 = 1 \to z_1 = 0.5$ và $x_2 = 3 \to z_2 = 1.5$: xác suất của mẫu $y=1$ đã tăng từ $0.5$ lên $\sigma(1.5) \approx 0.818$.

## 6. Bám sát từng hàm trong bài tập thực hành

Bài tập [bai_tap_thuc_hanh.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay03_Tuan3_KNN_LogisticRegression/bai_tap_thuc_hanh.py) gồm 6 hàm:

Hàm `knn_classify_predict(X_train, y_train, X_test, k)` chuẩn hóa hình dáng 1D thành 2D `(N, 1)` nếu cần, kiểm tra `1 <= k <= N`, tính khoảng cách Euclid tới từng mẫu truy vấn, lấy `k` chỉ số nhỏ nhất bằng `np.argsort`, rồi đếm bằng `np.unique(..., return_counts=True)` để chọn nhãn nhiều phiếu nhất.

Hàm `standardize_no_leak(X_train, X_test)` tính `mean` và `std` theo `axis=0` chỉ trên `X_train`, thay những cột có `std == 0.0` thành `1.0` bằng `np.where(raw_std == 0.0, 1.0, raw_std)`, rồi trả về 4 giá trị `(X_train_scaled, X_test_scaled, mean, std)`.

Hàm `sigmoid(z)` chặn `z` bằng `np.clip(z_arr, -500.0, 500.0)` rồi trả về `1.0 / (1.0 + np.exp(-z_clip))`, hoạt động cho cả scalar lẫn mảng nhiều chiều.

Hàm `binary_cross_entropy(y_true, y_prob)` chặn `p` bằng `np.clip(..., 1e-15, 1.0 - 1e-15)` và trả về `float(-np.mean(yt * np.log(p) + (1.0 - yt) * np.log(1.0 - p)))`.

Hàm `fit_logistic_gd(X_train, y_train, lr=0.1, epochs=1000, l2=0.0)` khởi tạo `w = np.zeros(d)` và `b = 0.0`. Trong mỗi epoch, tính `p = sigmoid(X @ w + b)`, ghi `loss` (gồm cả `0.5 * l2 * np.sum(w ** 2)`), tính `diff = p - y`, `dW = (X.T @ diff) / N + l2 * w`, `db = np.mean(diff)`, rồi trừ `lr * dW` và `lr * db`. Trả về `(w, float(b), losses)`.

Hàm `predict_logistic(X, w, b, threshold=0.5)` tính xác suất `probs = sigmoid(X @ w + b)` và chuyển thành nhãn nguyên `int64` bằng `(probs >= threshold).astype(np.int64)`, trả về `(y_pred, probs)`. Test cuối dùng [Admission_Predict.csv](file:///d:/MachineLearning/Week3/Admission_Predict.csv) (bỏ cột 0 `Serial No.`, gán nhãn `1` nếu `Chance of Admit >= 0.75`), chuẩn hóa không rò rỉ dữ liệu rồi kiểm tra độ chính xác trên tập test đạt ít nhất 80%.

Chạy kiểm tra tại PowerShell:

```powershell
d:\MachineLearning\FinalProject\work\.venv\Scripts\python.exe d:\MachineLearning\OnTapThucHanh\Ngay03_Tuan3_KNN_LogisticRegression\bai_tap_thuc_hanh.py
```

## 7. Các bẫy dễ mất điểm và câu hỏi tự kiểm tra

Năm lỗi dễ gặp gồm: quên `np.clip` trong `sigmoid` (gặp `z = -1000` gây tràn `exp`), quên `np.clip` xác suất `p` trong `binary_cross_entropy` (gặp `p = 0` hoặc `p = 1` sinh `nan`), tính `mean, std` trên cả `X_train` và `X_test`, quên chia cho `N` trong `dW` và `db` (gradient quá lớn làm `w` nổ ngay bước đầu), và viết ngược dấu cập nhật `w += lr * dW` khi đang dùng `diff = p - y`.

Năm câu hỏi tự kiểm tra trước khi xem [dap_an_tham_khao.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay03_Tuan3_KNN_LogisticRegression/dap_an_tham_khao.py):
1. Tại sao Hồi quy tuyến tính không phù hợp cho phân loại nhị phân 0/1 khi dữ liệu có điểm ngoại lai?
2. Log-odds là gì và mặt phẳng $\mathbf{w}^T\mathbf{x} + b = 0$ tương ứng với xác suất $\sigma(z)$ bằng bao nhiêu?
3. Giải thích vì sao MSE kết hợp với Sigmoid tạo ra hàm mất mát khó tối ưu hơn Binary Cross-Entropy.
4. Nếu có một cột đặc trưng không đổi (toàn bằng `5.0`) trong `X_train`, điều gì xảy ra khi chuẩn hóa Z-score nếu không xử lý `std == 0`?
5. So sánh công thức cập nhật Batch Gradient Descent `w -= lr * (X.T @ (p - y)) / N` với công thức SGD trong notebook Tuần 3 `w = w + eta * (yi - zi) * xi`.
