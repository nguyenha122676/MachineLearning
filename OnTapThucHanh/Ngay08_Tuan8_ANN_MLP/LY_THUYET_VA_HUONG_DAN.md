# Ngày 8: Artificial Neural Network (ANN / MLP) và Backpropagation

Tài liệu hôm nay bám sát bài giảng tuần 8 trong [thuchanh_bai_ANN_MLP_2024.pdf](file:///d:/MachineLearning/week8/thuchanh_bai_ANN_MLP_2024.pdf), hai notebook [NguyenHaiAnh_24001968_week8_ann_mlp.ipynb](file:///d:/MachineLearning/week8/NguyenHaiAnh_24001968_week8_ann_mlp.ipynb) và [PCA_ANN_Face_Classification.ipynb](file:///d:/MachineLearning/week8/PCA_ANN_Face_Classification.ipynb), bộ dữ liệu [iris.csv](file:///d:/MachineLearning/Week2/iris.csv) và [Dry_Bean_Dataset.csv](file:///d:/MachineLearning/week8/Dry_Bean_Dataset.csv), cùng file bài tập [bai_tap_thuc_hanh.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay08_Tuan8_ANN_MLP/bai_tap_thuc_hanh.py). Khi cần tra cứu nhanh cú pháp NumPy, bạn mở [cam_nang_numpy_pandas_sklearn_hoc_may.md](file:///C:/Users/bronz/.gemini/antigravity/brain/1d0bec6d-a54e-4554-8659-ef83ce70d909/cam_nang_numpy_pandas_sklearn_hoc_may.md).

Mục tiêu của ngày cuối là nắm trọn cấu trúc mạng MLP một tầng ẩn theo quy ước ma trận cột `(d0, N)` của bài giảng tuần 8, chứng minh từng dòng công thức Lan truyền ngược (Backpropagation) bằng quy tắc dây chuyền, kiểm tra đạo hàm bằng Numerical Gradient Check và tự viết mạng hoàn chỉnh chạy được cả dữ liệu xoắn ốc phi tuyến (Spiral) lẫn Iris bằng NumPy thuần.

## 1. Lịch trình 4 đến 5 tiếng

- Giờ 1: Đọc mục 2 và mục 3 để hiểu vì sao cần hàm kích hoạt phi tuyến và toàn bộ phép tính Forward + Backpropagation.
- Giờ 2: Tự làm ví dụ tính tay ở mục 4 cho 1 mẫu 2 chiều, đối chiếu từng con số `Z1, A1, Z2, Yhat, dW2, dW1`.
- Giờ 3 đến 4: Đọc mục 5 rồi viết đủ 7 hàm trong [bai_tap_thuc_hanh.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay08_Tuan8_ANN_MLP/bai_tap_thuc_hanh.py), chạy kiểm tra sao cho GradCheck PASS và đạt 10.0 / 10.0.
- Nửa tiếng cuối: Đọc lại [dap_an_tham_khao.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay08_Tuan8_ANN_MLP/dap_an_tham_khao.py) và tóm tắt bảng kích thước ma trận ra giấy nháp.

## Hiểu nhanh qua chuyện đời thường

Bạn đặt 4 điểm trắng đen nằm xen kẽ ở bốn góc bàn cờ (bài toán XOR) hay nhiều dải màu xoắn vào nhau như vỏ ốc (dữ liệu Spiral) lên một tờ giấy và chỉ được dùng đúng một nhát kéo thẳng (mạng 1 tầng). Dù xoay thước góc nào bạn cũng không cắt rời hai màu được. Cách giải quyết của mạng MLP là gập tờ giấy qua vài nếp gấp ở tầng ẩn kèm hàm phi tuyến ReLU sao cho các điểm cùng màu dồn về một phía, rồi tầng cuối cùng mới cắt một nhát thẳng là tách sạch.

Quá trình học của mạng hai tầng giống hệt dây chuyền bếp ăn có hai khâu: khâu 1 sơ chế (tầng ẩn), khâu 2 nêm nếm (tầng ra). Khi khách chê món hơi mặn (hàm Loss báo lỗi ở đầu ra), bếp trưởng lần ngược từ cuối dây chuyền lên đầu (Backpropagation): khâu nêm nếm nhận trách nhiệm trực tiếp (`dW2`), rồi truyền phần sai số tương ứng ngược về cho khâu sơ chế (`dA1` rồi qua ReLU thành `dW1`) để mỗi khâu tự gia giảm đúng phần của mình.

## 2. Giới hạn tuyến tính và các hàm kích hoạt phi tuyến

Perceptron và Softmax Regression chỉ vẽ được ranh giới phẳng (đường thẳng trong 2D, mặt phẳng trong 3D). Với bài toán XOR hay dữ liệu nhiều vòng xoắn đan xen (Spiral), không tồn tại đường thẳng nào tách sạch các lớp. Mạng đa tầng (MLP) giải quyết việc này bằng cách xếp nối tiếp tầng ẩn có hàm kích hoạt phi tuyến $g(\cdot)$ trước tầng đầu ra.

### Chứng minh vì sao bắt buộc phải có hàm kích hoạt phi tuyến

Giả sử bạn xếp hai tầng tuyến tính liên tiếp mà không đặt hàm phi tuyến ở giữa:

$$
A^{(1)} = Z^{(1)} = W_1^T X + b_1, \qquad Z^{(2)} = W_2^T A^{(1)} + b_2
$$

Thế $A^{(1)}$ vào $Z^{(2)}$:

$$
Z^{(2)} = W_2^T (W_1^T X + b_1) + b_2 = (W_1 W_2)^T X + (W_2^T b_1 + b_2) = W_{\text{mới}}^T X + b_{\text{mới}}
$$

Hai tầng tuyến tính gộp lại vẫn chỉ tạo ra đúng một phép biến đổi tuyến tính duy nhất, hoàn toàn tương đương mạng 1 tầng và bất lực trước dữ liệu XOR hay Spiral. Hàm kích hoạt phi tuyến $g(\cdot)$ chặn sự suy biến này.

### Ba hàm kích hoạt phổ biến và đạo hàm

| Hàm kích hoạt | Công thức $g(z)$ | Đạo hàm $g'(z)$ | Ghi chú thực hành |
| :--- | :--- | :--- | :--- |
| ReLU | $\max(0, z)$ | $\begin{cases} 1 & \text{nếu } z > 0 \\ 0 & \text{nếu } z \le 0 \end{cases}$ | Mặc định cho tầng ẩn trong bài tập, tính nhanh, không bão hòa với $z > 0$ |
| Sigmoid | $\sigma(z) = \frac{1}{1 + e^{-z}}$ | $\sigma(z)(1 - \sigma(z))$ | Đầu ra $(0, 1)$, dễ gây triệt tiêu gradient khi $\|z\|$ lớn |
| Tanh | $\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}}$ | $1 - \tanh^2(z)$ | Đầu ra $(-1, 1)$, đối xứng quanh 0 tốt hơn Sigmoid |

Chú ý điểm khởi tạo trọng số (Symmetry Breaking): không bao giờ khởi tạo $W_1, W_2$ bằng toàn số 0. Việc này giống như tuyển 64 đầu bếp cho khâu sơ chế nhưng phát cho cả 64 người đúng một công thức y hệt nhau toàn số 0: lúc thử món mọi người làm ra vị giống hệt nhau, lúc sửa sai cũng tăng giảm hệt như nhau, thành ra 64 người hoạt động không khác gì 1 người. Trong tuần 8, ta khởi tạo nhỏ khác nhau theo phân phối chuẩn quanh 0:

$$
W_1 \sim 0.01 \cdot \mathcal{N}(0, 1), \quad b_1 = 0, \qquad W_2 \sim 0.01 \cdot \mathcal{N}(0, 1), \quad b_2 = 0
$$

## 3. Kiến trúc mạng 2 lớp theo quy ước cột và Backpropagation

Trong notebook tuần 8 của lớp (`NguyenHaiAnh_24001968_week8_ann_mlp.ipynb`) cũng như bài thực hành hôm nay, dữ liệu đầu vào `X_col` được đặt ở dạng **ma trận cột**: mỗi cột là 1 mẫu, tức là hình dạng `(d0, N)` với $d_0$ là số đặc trưng, $d_1$ là số nơ-ron tầng ẩn, $C$ là số lớp và $N$ là số mẫu. Hãy nhớ kỹ quy ước này để không nhầm với quy ước `(N, d)` ở các tuần trước.

### Bảng kích thước các ma trận (với `X_col` có shape `(d0, N)`)

- Đầu vào `X_col`: `(d0, N)`
- Tầng ẩn: `W1` kích thước `(d0, d1)`, `b1` kích thước `(d1, 1)`
- Tầng ra: `W2` kích thước `(d1, C)`, `b2` kích thước `(C, 1)`
- Nhãn One-Hot theo cột `Y_onehot_col`: `(C, N)` (mỗi cột chứa đúng một số `1.0` ở hàng tương ứng lớp đúng, phần còn lại `0.0`)

### Lan truyền thuận (Forward Pass)

1. Tiền kích hoạt tầng ẩn:
   $$
   Z^{(1)} = W_1^T X + b_1 \in \mathbb{R}^{d_1 \times N}
   $$
   (trong NumPy, `b1` kích thước `(d1, 1)` tự động broadcast dọc theo $N$ cột).
2. Kích hoạt ReLU tầng ẩn:
   $$
   A^{(1)} = \operatorname{ReLU}(Z^{(1)}) = \max(0, Z^{(1)}) \in \mathbb{R}^{d_1 \times N}
   $$
3. Logit tầng ra:
   $$
   Z^{(2)} = W_2^T A^{(1)} + b_2 \in \mathbb{R}^{C \times N}
   $$
4. Xác suất Softmax theo từng cột mẫu (trừ đi giá trị lớn nhất theo từng cột để ổn định số học như ngày 4):
   $$
   M_n = \max_{c} Z^{(2)}_{c, n}, \qquad \hat{Y}_{c, n} = \frac{\exp(Z^{(2)}_{c, n} - M_n)}{\sum_{k=1}^{C} \exp(Z^{(2)}_{k, n} - M_n)} \in \mathbb{R}^{C \times N}
   $$

### Hàm mất mát Cross-Entropy kèm điều chuẩn L2

$$
L = -\frac{1}{N} \sum_{n=1}^{N} \sum_{c=1}^{C} Y_{c, n} \ln(\hat{Y}_{c, n} + \varepsilon) + \frac{\lambda}{2} \left( \|W_1\|_F^2 + \|W_2\|_F^2 \right)
$$

Trong code tuần 8 và file thực hành, số hạng L2 được lấy trung bình hay lấy trực tiếp là $\frac{\lambda}{2}(\|W_1\|_F^2 + \|W_2\|_F^2)$ (không chia cho $N$ và không phạt các vector `b1`, `b2`), nên đạo hàm của phần phạt theo $W_1, W_2$ chính là $+\lambda W_1$ và $+\lambda W_2$.

### Lan truyền ngược (Backpropagation) bằng quy tắc dây chuyền

Đặt $E^{(2)} = \frac{\partial L}{\partial Z^{(2)}} \in \mathbb{R}^{C \times N}$ là sai số tại logit tầng ra. Tương tự chứng minh Softmax ở ngày 4, đạo hàm của hàm Cross-Entropy kết hợp Softmax theo $Z^{(2)}$ rút gọn rất đẹp thành:

$$
E^{(2)} = \frac{\partial L}{\partial Z^{(2)}} = \frac{\hat{Y} - Y}{N} \in \mathbb{R}^{C \times N}
$$

Từ $E^{(2)}$, ta áp dụng quy tắc dây chuyền ngược từ tầng ra về tầng ẩn:

1. Đạo hàm tầng ra (từ $Z^{(2)} = W_2^T A^{(1)} + b_2$):
   $$
   \frac{\partial L}{\partial W_2} = A^{(1)} \left( E^{(2)} \right)^T + \lambda W_2 \in \mathbb{R}^{d_1 \times C}
   $$
   $$
   \frac{\partial L}{\partial b_2} = \sum_{n=1}^{N} E^{(2)}_{:, n} \in \mathbb{R}^{C \times 1}
   $$

2. Truyền sai số về đầu ra tầng ẩn $A^{(1)}$:
   $$
   E_A^{(1)} = \frac{\partial L}{\partial A^{(1)}} = W_2 E^{(2)} \in \mathbb{R}^{d_1 \times N}
   $$

3. Đi ngược qua hàm ReLU (chỉ giữ nguyên gradient ở những vị trí $Z^{(1)} > 0$, chặn thành 0 ở nơi $Z^{(1)} \le 0$):
   $$
   E^{(1)} = \frac{\partial L}{\partial Z^{(1)}} = E_A^{(1)} \odot \mathbb{I}(Z^{(1)} > 0) \in \mathbb{R}^{d_1 \times N}
   $$

4. Đạo hàm tầng ẩn (từ $Z^{(1)} = W_1^T X + b_1$):
   $$
   \frac{\partial L}{\partial W_1} = X \left( E^{(1)} \right)^T + \lambda W_1 \in \mathbb{R}^{d_0 \times d_1}
   $$
   $$
   \frac{\partial L}{\partial b_1} = \sum_{n=1}^{N} E^{(1)}_{:, n} \in \mathbb{R}^{d_1 \times 1}
   $$

Cách kiểm tra nhanh không bao giờ nhầm dấu hay nhầm chuyển vị: chiều của $\frac{\partial L}{\partial W}$ phải khớp tuyệt đối với chiều của $W$. Chẳng hạn $A^{(1)}$ là `(d1, N)` và $(E^{(2)})^T$ là `(N, C)` nhân vào cho `(d1, C)`, đúng bằng chiều của `W2`.

### Kiểm tra đạo hàm bằng sai phân trung tâm (Numerical Gradient Check)

Trước khi huấn luyện lâu, ta kiểm tra gradient giải tích đối chiếu với sai phân trung tâm cho từng phần tử $\theta_k$ (với $\varepsilon = 10^{-5}$). Việc này giống như thử nhích giá một nguyên liệu lên 1 đồng rồi xem tổng hóa đơn có tăng đúng bằng con số mà công thức sổ sách báo ra hay không:

$$
g_{\text{num}}(\theta_k) = \frac{L(\theta_k + \varepsilon) - L(\theta_k - \varepsilon)}{2\varepsilon}
$$

Sau đó đo sai số tương đối giữa vector đạo hàm giải tích $g_{\text{ana}}$ và vector đạo hàm số $g_{\text{num}}$:

$$
\text{rel\_err} = \frac{\|g_{\text{ana}} - g_{\text{num}}\|_2}{\max(\|g_{\text{ana}}\|_2 + \|g_{\text{num}}\|_2, 10^{-12})}
$$

Nếu code Backprop đúng chuẩn, $\text{rel\_err}$ phải nhỏ hơn $10^{-6}$ (hoặc $10^{-7}$). Nếu $\text{rel\_err} > 10^{-4}$, chắc chắn một phép tính trong Backprop bị sai chiều, sai hệ số $1/N$, thiếu $+\lambda W$ hoặc sai điều kiện `Z <= 0`.

## 4. Ví dụ tính tay 1 mẫu cho mạng MLP nhỏ

Xét mạng cực nhỏ với $d_0 = 2, d_1 = 2, C = 2$, $N = 1$ mẫu và $\lambda = 0$.
Cho đầu vào $X = \begin{bmatrix} 1 \\ -1 \end{bmatrix}$, nhãn thật là lớp 0 nên $Y = \begin{bmatrix} 1 \\ 0 \end{bmatrix}$.
Cho bộ trọng số ban đầu:

$$
W_1 = \begin{bmatrix} 1 & 1 \\ -1 & 2 \end{bmatrix}, \quad b_1 = \begin{bmatrix} 0 \\ 0 \end{bmatrix}, \qquad W_2 = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}, \quad b_2 = \begin{bmatrix} 0 \\ 0 \end{bmatrix}
$$

1. Forward pass:
   - $Z^{(1)} = W_1^T X + b_1 = \begin{bmatrix} 1 & -1 \\ 1 & 2 \end{bmatrix} \begin{bmatrix} 1 \\ -1 \end{bmatrix} = \begin{bmatrix} 2 \\ -1 \end{bmatrix}$.
   - $A^{(1)} = \operatorname{ReLU}(Z^{(1)}) = \begin{bmatrix} 2 \\ 0 \end{bmatrix}$ (nơ-ron ẩn thứ hai bị khóa về 0 vì $-1 \le 0$).
   - $Z^{(2)} = W_2^T A^{(1)} + b_2 = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix} \begin{bmatrix} 2 \\ 0 \end{bmatrix} = \begin{bmatrix} 2 \\ 0 \end{bmatrix}$.
   - Softmax với $e^2 \approx 7.389$, $e^0 = 1$:
     $$
     \hat{Y}_0 = \frac{7.389}{8.389} \approx 0.8808, \qquad \hat{Y}_1 = \frac{1}{8.389} \approx 0.1192
     $$
   - Loss: $L = -\ln(0.8808) \approx 0.1269$.

2. Backward pass ($N = 1$):
   - $E^{(2)} = \frac{\hat{Y} - Y}{1} = \begin{bmatrix} 0.8808 - 1 \\ 0.1192 - 0 \end{bmatrix} = \begin{bmatrix} -0.1192 \\ 0.1192 \end{bmatrix}$.
   - $\frac{\partial L}{\partial W_2} = A^{(1)} (E^{(2)})^T = \begin{bmatrix} 2 \\ 0 \end{bmatrix} \begin{bmatrix} -0.1192 & 0.1192 \end{bmatrix} = \begin{bmatrix} -0.2384 & 0.2384 \\ 0 & 0 \end{bmatrix}$.
   - $\frac{\partial L}{\partial b_2} = E^{(2)} = \begin{bmatrix} -0.1192 \\ 0.1192 \end{bmatrix}$.
   - $E_A^{(1)} = W_2 E^{(2)} = \begin{bmatrix} -0.1192 \\ 0.1192 \end{bmatrix}$.
   - Đi ngược ReLU: vì $Z^{(1)}_0 = 2 > 0$ và $Z^{(1)}_1 = -1 \le 0$, mặt nạ là $\begin{bmatrix} 1 \\ 0 \end{bmatrix}$ nên:
     $$
     E^{(1)} = \begin{bmatrix} -0.1192 \cdot 1 \\ 0.1192 \cdot 0 \end{bmatrix} = \begin{bmatrix} -0.1192 \\ 0 \end{bmatrix}
     $$
   - $\frac{\partial L}{\partial W_1} = X (E^{(1)})^T = \begin{bmatrix} 1 \\ -1 \end{bmatrix} \begin{bmatrix} -0.1192 & 0 \end{bmatrix} = \begin{bmatrix} -0.1192 & 0 \\ 0.1192 & 0 \end{bmatrix}$.
   - $\frac{\partial L}{\partial b_1} = E^{(1)} = \begin{bmatrix} -0.1192 \\ 0 \end{bmatrix}$.

Quan sát cột 2 của $\frac{\partial L}{\partial W_1}$ bằng 0 hoàn toàn do nơ-ron ẩn 2 đang tắt ở Forward pass (`Z1[1] <= 0`). Đây cũng là bản chất hiện tượng "dying ReLU" nếu quá nhiều mẫu rơi vào miền âm.

## 5. Ánh xạ công thức sang code trong bài thực hành

File [bai_tap_thuc_hanh.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay08_Tuan8_ANN_MLP/bai_tap_thuc_hanh.py) sử dụng trọn vẹn quy ước cột `(d0, N)` ở trên và yêu cầu cài đặt đúng 7 hàm:

1. `relu(Z)`
   Tính `np.maximum(0.0, Z)` cho mảng NumPy bất kỳ.

2. `relu_backward(dA, Z)`
   Tạo bản sao `dZ = np.array(dA, dtype=np.float64, copy=True)`, gán `dZ[Z <= 0.0] = 0.0` rồi trả về `dZ`. Luôn nhớ `copy=True` để không sửa trực tiếp vào biến `dA` bên ngoài.

3. `init_ann_params(d0, d1, C, seed=42)`
   Tạo bộ sinh số ngẫu nhiên `rng = np.random.default_rng(seed)` rồi trả về dictionary gồm 4 khóa:
   - `"W1"`: `0.01 * rng.standard_normal((d0, d1))`
   - `"b1"`: `np.zeros((d1, 1), dtype=np.float64)`
   - `"W2"`: `0.01 * rng.standard_normal((d1, C))`
   - `"b2"`: `np.zeros((C, 1), dtype=np.float64)`
   Việc nhân `0.01` giúp `Z1, Z2` ở epoch đầu nằm gần 0, tránh tràn số hay gradient quá lớn ở những bước đầu tiên.

4. `ann_forward(X_col, params)`
   Giải nén `W1, b1, W2, b2 = params["W1"], params["b1"], params["W2"], params["b2"]`:
   - `Z1 = W1.T @ X_col + b1`
   - `A1 = relu(Z1)`
   - `Z2 = W2.T @ A1 + b2`
   - Tính Softmax ổn định theo cột (`axis=0`): `Z2_shift = Z2 - np.max(Z2, axis=0, keepdims=True)`, `exp_Z2 = np.exp(Z2_shift)`, `Yhat = exp_Z2 / np.sum(exp_Z2, axis=0, keepdims=True)`.
   Trả về `(Yhat, {"Z1": Z1, "A1": A1, "Z2": Z2})`.

5. `ann_loss_and_backward(X_col, Y_onehot_col, params, cache, l2=0.0)`
   Nhận `Y_onehot_col` `(C, N)`, `cache` từ `ann_forward` và hệ số `l2`:
   - Tính lại `Z2 = cache["Z2"]` và `Yhat` ổn định (hoặc truyền vào từ ngoài; trong [dap_an_tham_khao.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay08_Tuan8_ANN_MLP/dap_an_tham_khao.py), hàm tự tính lại `Yhat` ngay từ `cache["Z2"]` nên chữ ký không cần truyền thêm `Yhat`).
   - Số mẫu `N = X_col.shape[1]`, hằng số chống `log(0)` là `eps = 1e-12`.
   - `ce_loss = -np.sum(Y_onehot_col * np.log(Yhat + eps)) / N`
   - `reg_loss = 0.5 * l2 * (np.sum(W1 ** 2) + np.sum(W2 ** 2))`
   - `loss = float(ce_loss + reg_loss)`
   - Tính `E2 = (Yhat - Y_onehot_col) / N` (kích thước `(C, N)`), rồi lần lượt:
     - `dW2 = A1 @ E2.T + l2 * W2`
     - `db2 = np.sum(E2, axis=1, keepdims=True)`
     - `dA1 = W2 @ E2`
     - `E1 = relu_backward(dA1, Z1)`
     - `dW1 = X_col @ E1.T + l2 * W1`
     - `db1 = np.sum(E1, axis=1, keepdims=True)`
   Trả về `(loss, {"dW1": dW1, "db1": db1, "dW2": dW2, "db2": db2})`.

6. `fit_ann(X_col, y_idx, C, d1=64, lr=0.5, epochs=1500, l2=1e-4, seed=42)`
   Hàm vòng lặp huấn luyện Full-Batch Gradient Descent:
   - Khởi tạo `d0, N = X_col.shape` và `params = init_ann_params(d0, d1, C, seed=seed)`.
   - Chuyển vector nhãn `y_idx` `(N,)` thành ma trận One-Hot cột `Y_onehot_col` `(C, N)` bằng `Y_onehot_col = np.zeros((C, N), dtype=np.float64); Y_onehot_col[y_idx, np.arange(N)] = 1.0`.
   - Ở mỗi epoch: gọi `_, cache = ann_forward(X_col, params)`, rồi `loss, grads = ann_loss_and_backward(X_col, Y_onehot_col, params, cache, l2=l2)`, lưu `losses.append(loss)`, và cập nhật cả 4 tham số `W1, b1, W2, b2` theo dạng `params[k] -= lr * grads["d" + k]`.
   - Trả về `(params, losses)`. Với thiết lập mặc định trên bài kiểm thử, mạng đạt 97.2% trên dữ liệu Spiral 3 nhánh và 100.0% trên dữ liệu Iris.

7. `predict_ann(X_col, params)`
   Chạy `Yhat, _ = ann_forward(X_col, params)` và trả về `np.argmax(Yhat, axis=0)` (mảng 1 chiều `(N,)` chứa chỉ số lớp từ `0` đến `C-1`).

## 6. Lỗi hay gặp khi cài đặt ANN bằng NumPy

- Nhầm trục ở Softmax và `sum`: với ma trận cột `(C, N)`, Softmax cộng và lấy max theo `axis=0, keepdims=True` (dọc theo các lớp cho từng mẫu), còn `db1, db2` lấy tổng theo `axis=1, keepdims=True` (cộng ngang tất cả `N` mẫu). Nếu đảo ngược `axis=0` và `axis=1`, GradCheck sẽ báo lỗi ngay lập tức.
- Quên `keepdims=True` khi tính `db1` hoặc `db2`: kết quả bị co thành mảng 1 chiều `(d1,)` hoặc `(C,)` thay vì `(d1, 1)` hoặc `(C, 1)`. Lúc cập nhật `b1 -= lr * db1`, NumPy broadcast `(d1, 1)` trừ `(d1,)` thành ma trận vuông `(d1, d1)` làm bùng nổ kích thước tham số ở bước sau.
- Quên chia `N` ở `E2 = (Yhat - Y_onehot_col) / N` hoặc chia thừa `N` ở `reg_loss` nhưng quên chia ở gradient `dW`: cả hai lỗi này đều bị Numerical Gradient Check phát hiện rất dễ dàng.

## 7. Checklist kết thúc ngày 8

- Tự chứng minh được tại sao mạng nhiều tầng tuyến tính suy biến thành 1 tầng nếu thiếu hàm phi tuyến.
- Thuộc bảng shape của `X_col, W1, b1, Z1, A1, W2, b2, Z2, Yhat` theo quy ước cột `(d0, N)`.
- Viết trơn tru Forward Pass, Backpropagation và GradCheck mà không cần nhìn đáp án.
- Chạy [bai_tap_thuc_hanh.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay08_Tuan8_ANN_MLP/bai_tap_thuc_hanh.py) pass cả GradCheck, Spiral và Iris với điểm 10.0 / 10.0.
