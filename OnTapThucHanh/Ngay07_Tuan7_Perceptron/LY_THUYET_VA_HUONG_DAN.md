# Ngày 7: Perceptron Learning Algorithm (PLA) và phân loại tuyến tính

Tài liệu hôm nay bám sát bài giảng tuần 7 trong [thuchanh_bai_Perceptron_2025.pdf](file:///d:/MachineLearning/week7/thuchanh_bai_Perceptron_2025.pdf), notebook [NguyenHaiAnh_24001968_week7_perceptron.ipynb](file:///d:/MachineLearning/week7/NguyenHaiAnh_24001968_week7_perceptron.ipynb), bộ dữ liệu [sonar.all-data.csv](file:///d:/MachineLearning/week7/sonar.all-data.csv) và [framingham.csv](file:///d:/MachineLearning/week7/framingham.csv), cùng bộ code thực hành [bai_tap_thuc_hanh.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay07_Tuan7_Perceptron/bai_tap_thuc_hanh.py). Nếu quên hàm NumPy cơ bản, bạn mở lại [cam_nang_numpy_pandas_sklearn_hoc_may.md](file:///C:/Users/bronz/.gemini/antigravity/brain/1d0bec6d-a54e-4554-8659-ef83ce70d909/cam_nang_numpy_pandas_sklearn_hoc_may.md).

Mục tiêu của ngày 7 là nắm chắc hai ý: mặt siêu phẳng phân tách tuyến tính hoạt động ra sao trong không gian $d$ chiều, và tại sao quy tắc cập nhật cộng thêm $y_i x_i$ của PLA luôn đưa siêu phẳng quay về đúng phía khi dữ liệu tách tuyến tính được, đồng thời dùng thuật toán Pocket để giữ nghiệm tốt nhất trên dữ liệu thật có nhiễu như `sonar.all-data.csv` hay `framingham.csv`.

## 1. Lịch trình 4 đến 5 tiếng

- Giờ 1: Đọc kỹ mục 2 và mục 3 bên dưới, tự tính tay ví dụ 2 điểm trong mục 4 trước khi xem kết quả.
- Giờ 2: Đọc mục 5 để đối chiếu từng hàm trong [bai_tap_thuc_hanh.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay07_Tuan7_Perceptron/bai_tap_thuc_hanh.py) và xem quy ước nhãn `+1 / -1`.
- Giờ 3 đến 4: Tự cài đặt toàn bộ 5 hàm trong `bai_tap_thuc_hanh.py` bằng NumPy thuần, chạy script chấm điểm cho tới khi đạt 10.0 / 10.0.
- Nửa tiếng cuối: So sánh code của mình với [dap_an_tham_khao.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay07_Tuan7_Perceptron/dap_an_tham_khao.py) và làm lại mà không mở tài liệu.

## Hiểu nhanh qua chuyện đời thường

Nhân viên ngân hàng xét hồ sơ vay vốn dựa trên mấy con số như thu nhập, tiền tiết kiệm trừ đi khoản nợ hiện có. Mỗi chỉ số được nhân với một trọng số ưu tiên rồi cộng lại: tổng điểm từ 0 trở lên thì ký duyệt (`+1`), âm thì từ chối (`-1`). Đường ranh giới giữa hai quyết định đó chính là siêu phẳng $w^T x + b = 0$.

Quá trình học của Perceptron giống như tập ném bóng vào rổ. Quả nào ném trúng (dự đoán đúng nhãn) thì giữ nguyên góc tay, không sửa gì cả. Chỉ khi ném hụt (dự đoán sai) mới nhích góc tay về phía rổ một chút (`w += eta * y * x`). Nếu dữ liệu ngoài đời có nhiễu (như sóng âm trong `sonar.all-data.csv` hay bệnh án trong `framingham.csv`), không có góc tay nào trúng 100% mọi quả; thuật toán Pocket giống việc luôn ghi lại bộ thông số đạt kỷ lục ít lỗi nhất vào sổ bỏ túi để cuối buổi nộp lại bản tốt nhất.

## 2. Bài toán, siêu phẳng và nhãn `+1 / -1`

Perceptron là bộ phân loại nhị phân tuyến tính. Khác với Logistic Regression (ngày 3) dùng nhãn $\{0, 1\}$ và hàm sigmoid trả về xác suất, PLA dùng cặp nhãn đối xứng:

$$
y_i \in \{+1, -1\}
$$

Với một mẫu dữ liệu $x \in \mathbb{R}^d$, vector trọng số $w \in \mathbb{R}^d$ và hệ số chệch (bias) $b \in \mathbb{R}$, giá trị kích hoạt tuyến tính (activation hay score) là:

$$
z = w^T x + b = \sum_{j=1}^d w_j x_j + b
$$

Quy tắc dự đoán bằng hàm dấu (step/sign function):

$$
\hat{y} = \operatorname{sign}(w^T x + b) = \begin{cases} +1 & \text{nếu } w^T x + b \ge 0 \\ -1 & \text{nếu } w^T x + b < 0 \end{cases}
$$

Ranh giới quyết định (decision boundary) là tập hợp các điểm thỏa mãn $w^T x + b = 0$. Đây là một siêu phẳng (hyperplane) chia $\mathbb{R}^d$ thành hai nửa không gian: nửa dương ($w^T x + b \ge 0$) và nửa âm ($w^T x + b < 0$). Vector $w$ vuông góc với siêu phẳng và chỉ về phía lớp $+1$.

Trong không gian 2 chiều ($x = (x_1, x_2)^T$), phương trình đường thẳng phân cách là:

$$
w_1 x_1 + w_2 x_2 + b = 0 \implies x_2 = -\frac{w_1 x_1 + b}{w_2} \quad (w_2 \ne 0)
$$

Lưu ý quy ước hình dạng dữ liệu: trong các notebook tuần 7 đôi khi tác giả gộp $b$ thành phần tử đầu $w_0$ và mở rộng mỗi mẫu thành $\bar{x} = [1, x_1, \dots, x_d]^T$ dạng ma trận cột $(d+1, N)$. Ngược lại, trong bộ bài tập thực hành hôm nay, ta giữ tách riêng vector $w$ kích thước `(d,)` và số vô hướng `b`, còn ma trận dữ liệu `X` giữ nguyên dạng chuẩn scikit-learn `(N, d)` để dễ tính `X @ w + b`. Hai cách viết cho kết quả toán học giống hệt nhau.

## 3. Hàm mất mát Perceptron, dẫn xuất quy tắc cập nhật và thuật toán Pocket

### Điều kiện phân loại đúng hay sai

Vì $y_i \in \{+1, -1\}$ và $\hat{y}_i = \operatorname{sign}(z_i)$, một mẫu $x_i$ được phân loại đúng khi và chỉ khi $z_i$ và $y_i$ cùng dấu, tức $y_i (w^T x_i + b) > 0$ (hoặc $\ge 0$ nếu nằm đúng trên biên dương). Mẫu $x_i$ bị phân loại sai khi:

$$
\hat{y}_i \ne y_i \iff y_i (w^T x_i + b) \le 0 \quad (\text{chính xác theo ngưỡng } \ge 0\text{: sai khi } \hat{y}_i \ne y_i)
$$

### Hàm mất mát Perceptron Criterion

Nếu chỉ đếm số điểm sai (0-1 loss), hàm đếm bậc thang không có đạo hàm bằng số khác 0 ở mọi nơi. Perceptron thay bằng tổng khoảng cách đại số trên tập $\mathcal{M}$ gồm các điểm bị đoán sai:

$$
L(w, b) = \sum_{x_i \in \mathcal{M}} -y_i (w^T x_i + b)
$$

Với mỗi điểm $x_i \in \mathcal{M}$, vì đoán sai nên $-y_i(w^T x_i + b) \ge 0$, do đó $L(w, b) \ge 0$ và bằng $0$ khi không còn điểm nào sai.

Lấy gradient riêng phần tại một điểm sai $x_i \in \mathcal{M}$ (dùng SGD từng mẫu một):

$$
\nabla_w L_i = -y_i x_i, \qquad \frac{\partial L_i}{\partial b} = -y_i
$$

Áp dụng bước cập nhật Gradient Descent ngược hướng đạo hàm với tốc độ học $\eta > 0$:

$$
w \leftarrow w - \eta (-y_i x_i) = w + \eta y_i x_i
$$

$$
b \leftarrow b - \eta (-y_i) = b + \eta y_i
$$

Tại sao cộng $\eta y_i x_i$ giúp sửa lỗi? Thử tính giá trị kích hoạt mới tại chính điểm $x_i$ vừa sai:

$$
y_i \left( w_{\text{mới}}^T x_i + b_{\text{mới}} \right) = y_i (w^T x_i + b) + \eta y_i^2 (\|x_i\|_2^2 + 1)
$$

Vì $y_i^2 = 1$ và $\|x_i\|_2^2 + 1 > 0$, tích mới luôn tăng thêm một lượng dương $\eta (\|x_i\|_2^2 + 1)$. Sau một hoặc vài lần cập nhật, $y_i (w^T x_i + b)$ sẽ vượt qua 0 và điểm $x_i$ được phân loại đúng.

### Định lý hội tụ và Thuật toán Pocket (cho dữ liệu nhiễu)

- Khi dữ liệu tách tuyến tính được (linearly separable), Định lý Novikoff bảo đảm PLA thuần túy sẽ hội tụ về số lỗi bằng 0 sau hữu hạn bước cập nhật.
- Khi dữ liệu không tách tuyến tính được (như dữ liệu y tế hay sóng âm thực tế trong `sonar.all-data.csv`, `framingham.csv`), PLA sẽ dao động mãi không dừng và cập nhật cuối cùng chưa chắc là cập nhật tốt nhất. Để giải quyết, ta thêm một "túi áo" (Pocket Algorithm): khởi tạo `best_w, best_b` cùng `best_err = N + 1`. Giống như vừa đi săn kỷ lục vừa ghi chép vào sổ tay: hễ thấy một bộ trọng số mới ít lỗi hơn kỷ lục cũ thì chép đè vào túi ngay, để cuối buổi không bị mất nghiệm tốt nhất vì một bước sửa vội ở những mẫu nhiễu cuối cùng. Sau mỗi epoch (hoặc ngay sau lần cập nhật), đếm số điểm sai `err` trên toàn bộ tập train; nếu `err < best_err` thì lưu lại `best_w = w.copy()`, `best_b = b`, `best_err = err`. Khi hết `max_epochs`, thuật toán trả về `(best_w, best_b)` thay vì `(w, b)` cuối cùng.

### So sánh nhanh Perceptron và Logistic Regression (ngày 3)

| Tiêu chí | Perceptron (PLA) | Logistic Regression |
| :--- | :--- | :--- |
| Tập nhãn | $y \in \{+1, -1\}$ | $y \in \{0, 1\}$ |
| Đầu ra | Nhãn cứng $+1$ hoặc $-1$ qua $\operatorname{sign}(z)$ | Xác suất liên tục $\sigma(z) \in (0, 1)$ |
| Hàm mất mát | $\sum_{i \in \mathcal{M}} -y_i (w^T x_i + b)$ | Binary Cross-Entropy $-\frac{1}{N}\sum [y\ln\hat{y} + (1-y)\ln(1-\hat{y})]$ |
| Cách cập nhật | Chỉ sửa khi dự đoán sai ($\hat{y}_i \ne y_i$) | Cập nhật dựa trên mọi điểm kể cả khi đoán đúng nhưng tự tin thấp |
| Hành vi trên dữ liệu không tách tuyến tính | PLA gốc dao động mãi, cần Pocket giữ kỷ lục ít lỗi nhất | Hội tụ về cực tiểu duy nhất của hàm lồi Cross-Entropy |

## 4. Ví dụ tính tay 2 điểm cho PLA

Giả sử $\eta = 1.0$, khởi tạo $w = (0, 0)^T$, $b = 0$. Tập dữ liệu gồm 2 điểm:
- Điểm 1: $x^{(1)} = (1, 1)^T$, nhãn $y^{(1)} = +1$.
- Điểm 2: $x^{(2)} = (-1, -1)^T$, nhãn $y^{(2)} = -1$.

Ta duyệt lần lượt từng điểm trong epoch 1:

1. Xét $x^{(1)} = (1, 1)^T, y^{(1)} = +1$:
   Tính $z^{(1)} = w^T x^{(1)} + b = 0\cdot 1 + 0\cdot 1 + 0 = 0 \ge 0 \implies \hat{y}^{(1)} = +1$.
   Vì $\hat{y}^{(1)} = y^{(1)}$ (đoán đúng), không cập nhật $w, b$.

2. Xét $x^{(2)} = (-1, -1)^T, y^{(2)} = -1$:
   Tính $z^{(2)} = 0\cdot(-1) + 0\cdot(-1) + 0 = 0 \ge 0 \implies \hat{y}^{(2)} = +1$.
   Lúc này $\hat{y}^{(2)} = +1 \ne y^{(2)} = -1$ (đoán sai). Ta cập nhật:
   $$
   w \leftarrow (0, 0)^T + 1.0 \cdot (-1) \cdot (-1, -1)^T = (1, 1)^T
   $$
   $$
   b \leftarrow 0 + 1.0 \cdot (-1) = -1
   $$

Kiểm tra lại cả hai điểm với $w = (1, 1)^T, b = -1$ sang epoch 2:
- Với $x^{(1)} = (1, 1)^T$: $z^{(1)} = 1 + 1 - 1 = 1 \ge 0 \implies \hat{y}^{(1)} = +1$ (đúng).
- Với $x^{(2)} = (-1, -1)^T$: $z^{(2)} = -1 - 1 - 1 = -3 < 0 \implies \hat{y}^{(2)} = -1$ (đúng).

Số điểm sai trên toàn tập là 0, PLA dừng và hội tụ với đường phân tách $x_1 + x_2 - 1 = 0$.

## 5. Ánh xạ công thức sang code trong bài thực hành

Trong [bai_tap_thuc_hanh.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay07_Tuan7_Perceptron/bai_tap_thuc_hanh.py), dữ liệu được chuẩn bị sẵn dưới dạng mảng NumPy `(N, d)`. Dưới đây là đúng 5 hàm bạn cần hoàn thiện và ý nghĩa từng dòng cài đặt:

1. `to_pm_one(y, pos_label)`
   Nhận mảng nhãn bất kỳ `y` (ví dụ `'M'`/`'R'` trong Sonar hoặc `0`/`1` trong Framingham) và giá trị của lớp dương `pos_label`. Hàm chuyển mọi phần tử bằng `pos_label` thành `+1` và phần tử còn lại thành `-1`, ép kiểu `np.int64` bằng `np.where(np.asarray(y) == pos_label, 1, -1).astype(np.int64)`. Lưu ý trả về mảng 1 chiều `(N,)` đúng kiểu `int64` để phép nhân `y_pm[idx] * X[idx]` không bị lỗi kiểu chuỗi hay boolean.

2. `perceptron_predict_raw(X, w, b)`
   Nhận `X` hình dạng `(N, d)`, `w` hình dạng `(d,)` và số vô hướng `b`. Tính điểm tuyến tính `scores = X @ w + b` (kích thước `(N,)`). Sau đó áp quy tắc ngưỡng $\ge 0$: `np.where(scores >= 0.0, 1, -1).astype(np.int64)`. Rất nhiều lỗi chấm điểm xảy ra nếu viết `scores > 0.0` (làm điểm nằm trên biên $z = 0$ bị gán `-1`), nên cần giữ đúng dấu `>= 0.0` để khớp test case.

3. `count_misclassified(X, y_pm, w, b)`
   Gọi lại `y_pred = perceptron_predict_raw(X, w, b)`, đếm số vị trí khác nhãn thật bằng `int(np.sum(y_pred != y_pm))` rồi trả về kiểu `int` chuẩn của Python. Tránh viết điều kiện `y_pm * (X @ w + b) <= 0` vì tại $z = 0$ và $y = +1$, tích bằng $0$ nhưng hàm dự đoán `>= 0.0` lại đang đoán đúng `+1`. So sánh trực tiếp `y_pred != y_pm` luôn nhất quán với bước suy luận.

4. `fit_perceptron_pla(X_train, y_pm, eta=1.0, max_epochs=500, seed=42)`
   Hàm huấn luyện PLA kèm Pocket, trả về bộ 4 giá trị `(best_w, float(best_b), n_updates, converged)`:
   - Khởi tạo `N, d = X_train.shape`, `w = np.zeros(d, dtype=np.float64)`, `b = 0.0`, `rng = np.random.default_rng(seed)`.
   - Khởi tạo trạng thái Pocket: `best_w = w.copy()`, `best_b = b`, `best_err = count_misclassified(X_train, y_pm, w, b)`, `n_updates = 0`, `converged = False`.
   - Nếu `best_err == 0` ngay từ đầu thì gán `converged = True` và trả về luôn.
   - Ở mỗi epoch trong `range(max_epochs)`: xáo trộn thứ tự duyệt `order = rng.permutation(N)` và đặt `updates_in_epoch = 0`. Với từng `idx` trong `order`, tính `score = float(X_train[idx] @ w + b)` và `pred = 1 if score >= 0.0 else -1`. Nếu `pred != y_pm[idx]`, cập nhật `w += eta * y_pm[idx] * X_train[idx]`, `b += eta * float(y_pm[idx])`, tăng `n_updates += 1` và `updates_in_epoch += 1`.
   - Cuối mỗi epoch, đo lại lỗi toàn tập `err = count_misclassified(X_train, y_pm, w, b)`. Nếu `err < best_err` thì cập nhật lại `best_err = err`, `best_w = w.copy()`, `best_b = b`. Nếu `updates_in_epoch == 0` hoặc `err == 0`, đặt `converged = True` và thoát vòng lặp `break`.
   - Cuối hàm trả về `(best_w, float(best_b), n_updates, converged)`. Nhờ có Pocket, dù gặp dữ liệu nhiễu `sonar.all-data.csv` không hội tụ (`converged=False`), nghiệm trả về vẫn đạt độ chính xác tốt nhất trong suốt quá trình chạy (trên bộ kiểm thử mẫu đạt khoảng 77.78% test accuracy).

5. `decision_boundary_2d(w, b, x1_vals)`
   Dùng để vẽ hoặc kiểm tra đường phân cách trong không gian 2 chiều khi `w` có độ dài 2. Đầu tiên kiểm tra nếu `abs(float(w[1])) < 1e-12` thì ném `ValueError` (tránh chia cho 0 khi đường thẳng đứng song song trục tung). Nếu hợp lệ, biến đổi `x1_vals = np.asarray(x1_vals, dtype=np.float64)` rồi trả về `-(w[0] * x1_vals + float(b)) / w[1]`.

## 6. Mẹo thực hành và lỗi hay gặp

- Nhầm nhãn `{0, 1}` thay vì `{-1, +1}`: nếu giữ nhãn `0`, khi mẫu lớp 0 bị đoán sai thì lượng cập nhật $\eta y_i x_i = 0$, trọng số đứng yên mãi. Luôn gọi `to_pm_one` trước khi huấn luyện.
- Quên chuẩn hóa đặc trưng khi làm dữ liệu thật: dù PLA bất biến với phép co giãn đồng nhất nếu khởi tạo 0, trên dữ liệu có feature thang đo lệch nhau (ví dụ cột tuổi từ 30 đến 70, cột cholesterol từ 150 đến 500 trong `framingham.csv`), việc cộng `y * x` khiến trọng số dao động rất mạnh theo chiều lớn; chuẩn hóa Z-score trước khi đưa vào PLA (fit `mean, std` chỉ trên tập train) giúp đường phân cách ổn định hơn hẳn.
- Quên `w.copy()` khi lưu Pocket: viết `best_w = w` chỉ gán tham chiếu; những vòng lặp sau làm thay đổi `w` sẽ làm hỏng luôn `best_w`.

## 7. Checklist trước khi qua ngày 8

- Phân biệt được dạng vector `(w, b)` với cách gộp cột 1 vào `X_bar`.
- Tự giải thích được vì sao sau khi cộng `eta * y_i * x_i`, dấu của `y_i * (w^T x_i + b)` luôn dịch chuyển theo chiều đúng.
- Hiểu tại sao cần thuật toán Pocket và điều kiện dừng sớm `updates_in_epoch == 0`.
- Chạy [bai_tap_thuc_hanh.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay07_Tuan7_Perceptron/bai_tap_thuc_hanh.py) qua toàn bộ test và đạt 10.0 / 10.0.
