# TỔNG ÔN TẬP TUẦN 1: K-NN HỒI QUY & HỒI QUY TUYẾN TÍNH

> **Phạm vi:** Toàn bộ kiến thức Tuần 1 — từ lý thuyết cốt lõi, công thức toán đi thi, code NumPy tương ứng cho tới các bẫy hay gặp khi làm bài thực hành ([bai_tap_thuc_hanh.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay01_Tuan1_KNN_LinearRegression/bai_tap_thuc_hanh.py) & các bài tập `Week1/work`).

---

## 1. Bức tranh tổng thể trong 30 giây

Bài toán Tuần 1 là **Hồi quy (Regression)**: dự đoán một **số thực liên tục** ($y \in \mathbb{R}$, như điểm GPA, giá nhà, lượng nhiên liệu, độ dày nội trung mạc NTM).

- **Đầu vào $X$:** bảng 2 chiều shape `(N, d)` — $N$ hàng là $N$ mẫu, $d$ cột là $d$ đặc trưng.
- **Đầu ra $\mathbf{y}$:** mảng 1 chiều shape `(N,)`.

| Tiêu chí | K-NN Hồi quy | Linear Regression (OLS) |
|---|---|---|
| **Cách học** | **Học lười (Lazy):** không học công thức trước, lưu toàn bộ tập train | **Học tham số:** tìm bộ trọng số $\mathbf{w} = [w_0, w_1, \dots, w_d]$ |
| **Cách dự đoán** | Đo khoảng cách tới tập train, lấy trung bình $K$ hàng xóm gần nhất | Thay vào đường thẳng / siêu phẳng $\hat{y} = w_0 + w_1 x_1 + \dots + w_d x_d$ |
| **Ngoại suy** | **Không thể:** luôn nằm trong $[\min(y_{\text{train}}), \max(y_{\text{train}})]$ | **Có thể:** dự đoán vượt ngoài khoảng giá trị đã thấy theo xu hướng |
| **Thang đo dữ liệu** | **Rất nhạy:** cột số to át cột số nhỏ khi tính khoảng cách | **Không nhạy bằng:** trọng số $w_j$ tự co giãn bù theo đơn vị |
| **Đa cộng tuyến** | Không bị crash | Bị suy biến $X_{\text{bar}}^T X_{\text{bar}}$ $\rightarrow$ phải dùng `pinv` thay cho `inv` |

---

## 2. Sổ tay NumPy tối thiểu (dành cho người ngại Đại số tuyến tính)

Chỉ cần nhớ đúng **6 thao tác** dưới đây là viết được toàn bộ bài Tuần 1:

1. **Ép kiểu & chuẩn hóa shape:**
   - `arr = np.asarray(X, dtype=np.float64)`: ép đầu vào thành mảng số thực `float64`.
   - `if arr.ndim == 1: arr = arr.reshape(-1, 1)`: biến vector 1D `(N,)` thành bảng 1 cột `(N, 1)` (`-1` = tự tính số hàng).
   - `.reshape(1, -1)`: ép 1 điểm bất kỳ thành đúng **1 hàng** `(1, d)` để trừ hàng loạt với bảng `(N, d)`.
   - `.ravel()`: trải phẳng thành mảng 1 chiều `(N,)` (dùng cho `y`, `w` để tránh lỗi kích thước).
2. **Ghép cột sang trái:**
   - `np.hstack([cot_1, arr])`: ghép ngang hai bảng có **cùng số hàng** (`cot_1` đứng bên trái).
3. **Lật bảng (Chuyển vị `.T`):**
   - `X_bar.T`: xoay hàng thành cột, cột thành hàng. Bảng `(N, d+1)` thành `(d+1, N)`.
4. **Nhân ghép đôi rồi cộng (`@`):**
   - Khác dấu `*` (nhân từng ô). Phép `@` giống tính tổng hóa đơn đi chợ: `[2 táo, 3 cam] @ [10k, 20k] = 2×10 + 3×20`.
   - **Quy tắc khớp số ở giữa:** bảng `(A, K) @ (K, B)` $\rightarrow$ hai số `K` khớp nhau rồi triệt tiêu, kết quả ra `(A, B)`.
5. **Trục tính toán `axis`:**
   - `axis=1`: tính **theo từng hàng** (gộp các cột lại, kết quả dài bằng số hàng $N$).
   - `axis=0`: tính **theo từng cột** (gộp các hàng lại).
   - Không ghi `axis`: gộp toàn bộ bảng thành 1 số duy nhất.
6. **Hai hàm trong `np.linalg` (ngăn công cụ đại số tuyến tính):**
   - `np.linalg.norm(diff, axis=1)`: tính độ dài vector chuẩn $L_2$ (khoảng cách Euclid) cho từng hàng.
   - `np.linalg.pinv(A)`: giả nghịch đảo Moore-Penrose (giải ngược phương trình mà không bị sập khi gặp ma trận suy biến).

---

## 3. Phần A: K-NN cho bài toán Hồi quy

### Lý thuyết ngắn gọn
- Gặp điểm mới $\mathbf{x}_q$, thuật toán đi qua 3 bước: **Đo khoảng cách** $\rightarrow$ **Chọn $K$ hàng xóm gần nhất** $\rightarrow$ **Chia trung bình nhãn $y$ của $K$ hàng xóm đó**.
- Dù dữ liệu có nhiều đặc trưng ($d > 1$), bước đo khoảng cách sẽ **nén mỗi hàng thành đúng 1 con số khoảng cách**, nên danh sách khoảng cách luôn là mảng 1 chiều dài $N$.

### Công thức Toán $\leftrightarrow$ Code NumPy

| Bước | Công thức Toán | Code NumPy tương ứng |
|---|---|---|
| **1. Chuẩn hóa 1 điểm** | $\mathbf{x}_q \in \mathbb{R}^d$ | `q_arr = np.asarray(x_query, dtype=np.float64).reshape(1, -1)` |
| **2. Khoảng cách Euclid** | $d(\mathbf{x}_q, \mathbf{x}_i) = \|\mathbf{x}_i - \mathbf{x}_q\|_2 = \sqrt{\sum_{j=1}^{d} (x_{i,j} - x_{q,j})^2}$ | `dists = np.linalg.norm(X_arr - q_arr, axis=1)` |
| **3. Lấy $K$ chỉ số gần nhất** | $\mathcal{N}_K(\mathbf{x}_q) = \text{top-}K \text{ chỉ số nhỏ nhất của } d(\mathbf{x}_q, \mathbf{x}_i)$ | `nearest_idx = np.argsort(dists)[:k]` |
| **4. Dự đoán trung bình** | $\hat{y} = \frac{1}{K} \sum_{i \in \mathcal{N}_K(\mathbf{x}_q)} y_i$ | `pred = np.mean(y_tr[nearest_idx])` |

### Mẹo & Chú ý
- Luôn kiểm tra `1 <= k <= len(X_tr)` trước khi chạy; nếu sai thì `raise ValueError`.
- `np.argsort(dists)` trả về **vị trí (index)** theo thứ tự khoảng cách tăng dần, **không** trả về giá trị khoảng cách.
- Nếu dự đoán cho tập `X_test` có $M$ mẫu (kể cả khi $M = 1$ hoặc `X_test` dạng 1D), đầu ra **luôn phải là mảng 1D shape `(M,)`**.

---

## 4. Phần B: Hồi quy tuyến tính (Linear Regression)

### 4.1. Trường hợp 1 biến đầu vào (dùng để kiểm tra & tính tay khi thi giấy)

- **Hệ số tương quan Pearson $r$** (đo mức độ liên hệ tuyến tính giữa $x$ và $y$, nằm trong $[-1, 1]$):
  $$r = \frac{\sum_{i=1}^{N} (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_{i=1}^{N} (x_i - \bar{x})^2} \sqrt{\sum_{i=1}^{N} (y_i - \bar{y})^2}}$$
  - $r > 0$: cùng tăng; $r < 0$: ngược chiều; $r \approx 0$: không liên hệ tuyến tính.
- **Công thức nghiệm đường thẳng $\hat{y} = w_0 + w_1 x$:**
  $$w_1 = \frac{\sum_{i=1}^{N} (x_i - \bar{x})(y_i - \bar{y})}{\sum_{i=1}^{N} (x_i - \bar{x})^2}, \qquad w_0 = \bar{y} - w_1 \bar{x}$$

### 4.2. Trường hợp đa biến tổng quát (Ma trận & Normal Equation)

Để gộp hệ số chặn $w_0$ vào một phép nhân ma trận duy nhất, ta chèn cột toàn số `1.0` vào bên trái $X$ thành $X_{\text{bar}}$ có shape `(N, d + 1)`.

| Bước | Công thức Toán | Code NumPy tương ứng |
|---|---|---|
| **1. Thêm cột bias** | $X_{\text{bar}} = [\mathbf{1}, \; X]$ | `X_bar = np.hstack([np.ones((arr.shape[0], 1), dtype=np.float64), arr])` |
| **2. Phương trình dự đoán** | $\hat{\mathbf{y}} = X_{\text{bar}}\mathbf{w}$ | `y_hat = add_bias_column(X) @ np.asarray(w, dtype=np.float64).ravel()` |
| **3. Hàm mất mát RSS** | $\text{RSS}(\mathbf{w}) = \|X_{\text{bar}}\mathbf{w} - \mathbf{y}\|_2^2 = (X_{\text{bar}}\mathbf{w} - \mathbf{y})^T (X_{\text{bar}}\mathbf{w} - \mathbf{y})$ | `rss = float(np.sum((y_true - y_pred) ** 2))` |
| **4. Đạo hàm = 0 (Normal Eq.)** | $\nabla_{\mathbf{w}}\text{RSS} = 2 X_{\text{bar}}^T (X_{\text{bar}}\mathbf{w} - \mathbf{y}) = \mathbf{0} \implies X_{\text{bar}}^T X_{\text{bar}} \mathbf{w} = X_{\text{bar}}^T \mathbf{y}$ | `Xt = X_bar.T`; `A = Xt @ X_bar`; `b = Xt @ y_arr` |
| **5. Nghiệm OLS tổng quát** | $\mathbf{w}^* = (X_{\text{bar}}^T X_{\text{bar}})^+ X_{\text{bar}}^T \mathbf{y}$ | `w = np.linalg.pinv(X_bar.T @ X_bar) @ X_bar.T @ y_arr` |

### Mẹo nhớ công thức trong 10 giây (đi thi tự luận)
Nếu quên công thức nghiệm, viết 3 dòng nháp:
1. Xuất phát: $X_{\text{bar}} \mathbf{w} = \mathbf{y}$
2. Nhân $X_{\text{bar}}^T$ vào bên trái 2 vế (vì $X_{\text{bar}}$ là hình chữ nhật, không nghịch đảo trực tiếp được và hệ vốn vô nghiệm do dữ liệu có nhiễu):
   $$(X_{\text{bar}}^T X_{\text{bar}})\mathbf{w} = X_{\text{bar}}^T \mathbf{y}$$
3. Đưa cụm vuông $(X_{\text{bar}}^T X_{\text{bar}})$ sang vế phải bằng mũ $^+$ (giả nghịch đảo):
   $$\mathbf{w}^* = (X_{\text{bar}}^T X_{\text{bar}})^+ X_{\text{bar}}^T \mathbf{y}$$

> *(Tham khảo thêm: khi làm bài thực hành bằng thư viện ở `Week1/work` như [bai_tap_B4.py](file:///d:/MachineLearning/Week1/work/bai_tap_B4.py), dùng `LinearRegression().fit(X, y)`, lấy $w_0$ qua `.intercept_` và $[w_1, \dots, w_d]$ qua `.coef_` — kết quả khớp với `pinv`.)*

---

## 5. Phần C: Các độ đo đánh giá Hồi quy

Gọi $e_i = y_i - \hat{y}_i$ là sai số (phần dư) tại mẫu $i$ và $\bar{y} = \frac{1}{N}\sum_{i=1}^N y_i$.

| Độ đo | Công thức Toán | Code NumPy (`err = yt - yp`) | Ý nghĩa & Khi nào dùng |
|---|---|---|---|
| **RSS** | $\sum_{i=1}^{N} (y_i - \hat{y}_i)^2$ | `float(np.sum(err ** 2))` | Tổng sai số bình phương; dùng làm **hàm mất mát** để tối ưu OLS (phụ thuộc $N$). |
| **MSE** | $\frac{1}{N}\sum_{i=1}^{N} (y_i - \hat{y}_i)^2$ | `float(np.mean(err ** 2))` | Sai số bình phương trung bình; **phạt nặng** các điểm đoán lệch xa. |
| **RMSE** | $\sqrt{\text{MSE}}$ | `float(np.sqrt(mse))` | Mức sai lệch điển hình theo **đúng đơn vị thật của $y$**, vẫn phạt nặng lỗi lớn. |
| **MAE** | $\frac{1}{N}\sum_{i=1}^{N} \|y_i - \hat{y}_i\|$ | `float(np.mean(np.abs(err)))` | Sai số tuyệt đối trung bình; **ít bị kéo lệch bởi điểm ngoại lai (outlier)**. |
| **$R^2$** | $1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$ | `1.0 - rss / ss_tot` *(với `ss_tot = sum((yt - mean(yt))**2)`)* | So mô hình với cách đoán mò bằng trung bình $\bar{y}$: `1` = hoàn hảo, `0` = ngang đoán trung bình, `< 0` = tệ hơn đoán trung bình. |

**Hai chỉ số kiểm tra phần dư (gặp trong `bai_tap_B4.py`):**
- **Kỳ vọng phần dư:** $\bar{e} = \frac{1}{N}\sum e_i \leftrightarrow$ `np.mean(errors)` (kiểm tra mô hình có bị lệch hệ thống không; với OLS có $w_0$, trên tập train giá trị này $\approx 0$).
- **Phương sai phần dư:** $\frac{1}{N}\sum (e_i - \bar{e})^2 \leftrightarrow$ `np.var(errors)` (đo độ phân tán của sai số).

---

## 6. Danh sách 7 bẫy dễ mất điểm cần kiểm tra trước khi nộp

1. **Quên `reshape(-1, 1)` khi `X` chỉ có 1 đặc trưng (1D `(N,)`):** khiến `np.hstack` hoặc phép nhân/cộng bị lỗi chiều.
2. **Quên `.ravel()` cho `y` hoặc `w`:** nếu một bên là `(N, 1)` và một bên là `(N,)`, phép trừ `yt - yp` bị broadcast thành ma trận `(N, N)` sai hoàn toàn!
3. **Nhầm `axis=0` thay vì `axis=1` trong `np.linalg.norm`:** `axis=0` tính theo cột (ra shape `(d,)`), phải là `axis=1` để ra khoảng cách của từng mẫu `(N,)`.
4. **Dùng `np.linalg.inv` thay vì `np.linalg.pinv`:** crash `Singular matrix` ngay khi gặp hai cột đặc trưng tỷ lệ tuyến tính (đa cộng tuyến).
5. **Quên xử lý mẫu số `ss_tot == 0` khi tính `r2`:** gây lỗi chia cho `0` khi mọi nhãn `y_true` đều giống nhau (quy ước: trả về `1.0` nếu `rss == 0.0`, ngược lại `0.0`).
6. **Quên `add_bias_column(X)` ở hàm `predict`:** `fit` có thêm cột `1.0` thì `predict` bắt buộc cũng phải thêm cột `1.0` mới nhân khớp với `w`.
7. **Để IDE tự chèn `import` rác ở đầu file:** kiểm tra kỹ phần `import` đầu file (ví dụ `from Week1...` hoặc `from pandas...` tự sinh khi gõ code) để không bị `ModuleNotFoundError` hoặc vi phạm quy định bài thi pure NumPy.
