# Ngày 5 (Tuần 5): Giảm chiều dữ liệu bằng PCA (Principal Component Analysis)

Tài liệu gốc trong workspace gồm [thuchanh_bai4_PCA_KHDL_68.pdf](file:///d:/MachineLearning/week5/thuchanh_bai4_PCA_KHDL_68.pdf), [HUONG_DAN_TU_DUY_VA_LAM_BAI_WEEK5_PCA.md](file:///d:/MachineLearning/week5/HUONG_DAN_TU_DUY_VA_LAM_BAI_WEEK5_PCA.md), [iris.csv](file:///d:/MachineLearning/week5/iris.csv) và [pd_speech_features.csv](file:///d:/MachineLearning/week5/pd_speech_features.csv). Ngày hôm nay giải thích cơ chế giảm chiều không giám sát của PCA, hai cách cài đặt chuẩn (`eigh` và `svd`), cách khôi phục dữ liệu, chọn số chiều theo ngưỡng phương sai và chống rò rỉ dữ liệu.

## Lịch học 4 đến 5 tiếng

| Chặng | Thời gian | Nội dung thực hiện |
|---|---|---|
| Chặng 1 | 60 phút | Đọc Phần 1 và Phần 2: Hiểu bài toán tối đa hóa phương sai, hai con đường `eigh(C)` và `svd(X_c)`. |
| Chặng 2 | 60 phút | Làm lại bằng tay ví dụ 4 điểm 2D ở Phần 4 và nắm chắc công thức chiếu, khôi phục ở Phần 3. |
| Chặng 3 | 150 phút | Mở [bai_tap_thuc_hanh.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay05_Tuan5_PCA/bai_tap_thuc_hanh.py), hoàn thành 5 nhóm hàm `# TODO` và kiểm tra kết quả `eigh` khớp `svd` đạt 10.0 / 10.0. |
| Chặng 4 | 30 phút | Đối chiếu [dap_an_tham_khao.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay05_Tuan5_PCA/dap_an_tham_khao.py) và tự trả lời 5 câu hỏi cuối bài. |

## Hiểu nhanh qua chuyện đời thường

Muốn vẽ một con cá 3D lên tờ giấy 2D sao cho người xem nhận ra ngay đó là con cá gì, bạn phải chọn góc chụp. Nếu chĩa máy ảnh thẳng từ trước miệng cá chụp tới, bức ảnh chỉ thấy mỗi cái miệng tròn, mất sạch thông tin về chiều dài và vây đuôi. Nếu xoay máy chụp ngang thân cá, bạn giữ lại được gần như toàn bộ vóc dáng và các đường nét chính; hướng nhìn ngang đó chính là thành phần chính thứ nhất (`PC1`) có độ trải rộng (phương sai) lớn nhất, và hướng nhìn từ trên xuống vuông góc với nó là `PC2`.

Nếu đo chiều cao, sải tay và chiều dài chân của cả một lớp học, ba con số này tăng giảm gần như song song với nhau nên bị dư thừa thông tin. Ma trận hiệp phương sai đo đúng mức "đi cùng nhau" đó, và PCA gộp cả ba cột tương quan thành một trục chung gọi là "tầm vóc" (ứng với trị riêng lớn), rồi mạnh dạn bỏ qua các trục nhiễu lặt vặt phía sau. Trên bộ hoa `iris.csv` 4 chiều, chỉ cần giữ lại 2 trục đầu là giữ được khoảng 97.77% thông tin ban đầu.

## 1. Mục tiêu của PCA và yêu cầu chuẩn hóa dữ liệu

Khi dữ liệu có hàng trăm chiều (như 784 pixel của ảnh MNIST hoặc 754 đặc trưng âm thanh Parkinson), nhiều cột tương quan mạnh với nhau khiến mô hình học chậm và dễ học vẹt (curse of dimensionality).

PCA là kỹ thuật trích xuất đặc trưng không giám sát (không dùng nhãn `y`). Thay vì chọn giữ một vài cột gốc và vứt bỏ các cột còn lại, PCA xoay hệ trục tọa độ sang một hệ trục trực chuẩn mới $[\mathbf{u}_1, \mathbf{u}_2, \dots, \mathbf{u}_d]$ sao cho:
1. Trục $\mathbf{u}_1$ (thành phần chính thứ nhất, PC1) đi qua trọng tâm dữ liệu theo hướng mà phương sai của các hình chiếu đạt lớn nhất.
2. Trục $\mathbf{u}_2$ (PC2) vuông góc với $\mathbf{u}_1$ và giữ phương sai lớn thứ hai.
3. Các trục tiếp theo vuông góc từng đôi một với toàn bộ các trục trước và có phương sai giảm dần.

Vì PCA tìm hướng có phương sai lớn nhất, kết quả phụ thuộc vào đơn vị đo. Nếu cột 1 đo bằng milimet (phương sai hàng chục nghìn) và cột 2 đo bằng mét (phương sai nhỏ hơn 1), PCA sẽ bị cột 1 chi phối. Do đó với dữ liệu bảng khác đơn vị đo, cần chuẩn hóa Z-score (chỉ học `mean, std` trên tập Train) trước khi chạy PCA.

## 2. Hai cách giải PCA: Trị riêng hiệp phương sai và SVD

Cho ma trận huấn luyện $X_{\text{train}}$ shape `(N, d)`.

### Cách 1: Phân rã trị riêng của ma trận hiệp phương sai (`eigh`)

Trước hết dịch tâm dữ liệu về gốc tọa độ bằng cách trừ đi vector trung bình cột $\boldsymbol{\mu} = \frac{1}{N}\sum_{i=1}^N \mathbf{x}_i$. Việc này giống như đặt con cá vào chính giữa khung ngắm trước khi xoay máy ảnh: trục xoay chỉ đo độ trải rộng thực sự của vật thể chứ không bị kéo lệch sang gốc tọa độ trống rỗng:

$$X_c = X_{\text{train}} - \boldsymbol{\mu}$$

Ma trận hiệp phương sai mẫu $C$ (shape `(d, d)`, đối xứng và nửa xác định dương) là:

$$C = \frac{1}{N - 1} X_c^T X_c$$

Khi chiếu dữ liệu đã dịch tâm lên một vector đơn vị $\mathbf{u}$ ($\|\mathbf{u}\|_2 = 1$), phương sai của hình chiếu bằng $\mathbf{u}^T C \mathbf{u}$. Bài toán tối ưu $\max_{\|\mathbf{u}\|_2 = 1} \mathbf{u}^T C \mathbf{u}$ dùng nhân tử Lagrange dẫn về phương trình trị riêng:

$$C \mathbf{u} = \lambda \mathbf{u}$$

Trong đó vector riêng $\mathbf{u}_i$ là hướng thành phần chính thứ $i$, và trị riêng $\lambda_i$ chính là phương sai của dữ liệu dọc theo trục đó.

Khi gọi `eigvals, eigvecs = np.linalg.eigh(C)` trong NumPy, `eigh` đảm bảo trả về trị riêng thực (vì $C$ đối xứng), nhưng luôn xếp theo thứ tự tăng dần. Phải đảo ngược thứ tự lại để trục có phương sai lớn nhất đứng đầu: `eigvals = eigvals[::-1]`, `eigvecs = eigvecs[:, ::-1]`. Chuẩn hóa các thành phần thành ma trận $W_k$ shape `(k, d)` gồm $k$ hàng đầu của `eigvecs.T`.

### Cách 2: Phân rã giá trị kỳ dị SVD (`svd`)

Phân rã trực tiếp ma trận đã dịch tâm $X_c$ không cần nhân $X_c^T X_c$:

$$X_c = U \Sigma V^T$$

Trong đó $V^T$ là ma trận trực giao shape `(min(N, d), d)` đã được `np.linalg.svd(X_c, full_matrices=False)` sắp xếp sẵn theo thứ tự giảm dần của giá trị kỳ dị $S_i$. Thay vào công thức ma trận hiệp phương sai:

$$C = \frac{1}{N - 1} X_c^T X_c = \frac{1}{N - 1} (V \Sigma U^T)(U \Sigma V^T) = V \left(\frac{\Sigma^2}{N - 1}\right) V^T$$

Từ đồng nhất thức này rút ra hai kết quả: các hàng của $V^T$ chính là các vector riêng (thành phần chính) của $C$, và trị riêng tương ứng liên hệ trực tiếp với giá trị kỳ dị $S_i$ qua:

$$\lambda_i = \frac{S_i^2}{N - 1}$$

### Chọn số chiều $k$ theo tỷ lệ phương sai giữ lại

Tỷ lệ phương sai giải thích (Explained Variance Ratio) của thành phần thứ $i$ là:

$$\text{EVR}_i = \frac{\lambda_i}{\sum_{j=1}^{d} \lambda_j}$$

Tổng phương sai tích lũy sau $k$ thành phần là $\sum_{i=1}^k \text{EVR}_i$. Muốn giữ lại ít nhất ngưỡng $\tau$ (ví dụ 0.80 trong bài Parkinson hoặc 0.95 trong dự án), ta tính `cum = np.cumsum(evr)` rồi lấy chỉ số đầu tiên đạt ngưỡng cộng thêm `1` (do Python đánh số từ `0`): `k = int(np.flatnonzero(cum >= target_variance)[0] + 1)`.

## 3. Chiếu dữ liệu, khôi phục và quy tắc chống rò rỉ dữ liệu

Sau khi học được `mean` shape `(d,)` và `components` ($W_k$) shape `(k, d)` chỉ từ `X_train`:

- Phép chiếu giảm chiều từ `(M, d)` xuống `(M, k)`:
  $$Z = (X - \boldsymbol{\mu}) W_k^T$$
- Phép khôi phục ngược từ `(M, k)` về `(M, d)`:
  $$\hat{X} = Z W_k + \boldsymbol{\mu}$$

Khi giữ đủ $k = d$ chiều, vì $W_d^T W_d = I_d$, ta thu lại chính xác $\hat{X} = X$ với sai số tái tạo $\frac{1}{M}\|X - \hat{X}\|_F^2 = 0$. Khi $k < d$, sai số tái tạo đúng bằng tổng phương sai của $(d - k)$ chiều bị bỏ đi.

Quy tắc chống Data Leakage (minh họa trực tiếp trong bài Parkinson 754 chiều của Tuần 5): luôn chia `train_test_split` trước, sau đó mới gọi fit chuẩn hóa và fit PCA trên `X_train`, rồi chỉ gọi transform trên `X_test`. Nếu chạy PCA trên toàn bộ tập dữ liệu trước khi chia, các thành phần chính đã dùng thông tin của tập kiểm thử, làm độ chính xác đánh giá bị lạc quan sai lệch.

## 4. Ví dụ tính tay trên 4 điểm 2D

Cho 4 điểm: $(-2, -2), (-1, -1), (1, 1), (2, 2)$.

1. Trung bình $\boldsymbol{\mu} = [0, 0]$, nên $X_c = X$.
2. Tính ma trận hiệp phương sai $C = \frac{1}{4 - 1} X_c^T X_c$:
   $$\sum x_{i,1}^2 = 4 + 1 + 1 + 4 = 10, \quad \sum x_{i,1} x_{i,2} = 10, \quad \sum x_{i,2}^2 = 10 \implies C = \begin{bmatrix} 10/3 & 10/3 \\ 10/3 & 10/3 \end{bmatrix}$$
3. Giải $\det(C - \lambda I) = (\frac{10}{3} - \lambda)^2 - (\frac{10}{3})^2 = 0$ được hai trị riêng $\lambda_1 = \frac{20}{3}$, $\lambda_2 = 0$.
4. Tỷ lệ phương sai: $\text{EVR}_1 = \frac{20/3}{20/3 + 0} = 1.0$, $\text{EVR}_2 = 0.0$.
5. Vector riêng đơn vị ứng với $\lambda_1$: $\mathbf{u}_1 = \left[\frac{1}{\sqrt{2}}, \frac{1}{\sqrt{2}}\right]$. Chiếu 4 điểm về 1 chiều theo $Z = X_c \mathbf{u}_1^T$ được $[-2\sqrt{2}, -\sqrt{2}, \sqrt{2}, 2\sqrt{2}]$, khôi phục lại bằng $Z \mathbf{u}_1$ trả về nguyên vẹn 4 điểm ban đầu vì $\lambda_2 = 0$.

## 5. Bám sát từng hàm trong bài tập thực hành

Bài tập [bai_tap_thuc_hanh.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay05_Tuan5_PCA/bai_tap_thuc_hanh.py) gồm 5 nhóm hàm:

Hàm `center_and_scale(X_train, X_test, scale=True)` tính `mean` theo `axis=0` trên `X_train`. Nếu `scale=True`, tính `std` trên `X_train` và thay cột `std == 0` thành `1.0`; nếu `scale=False`, đặt `std = np.ones(d)`. Biến đổi cả `X_train` và `X_test` bằng `(X - mean) / std`, trả về `(X_tr_out, X_te_out, mean, std)`.

Hàm `pca_fit_eigh(X_train, n_components=None)` tính `X_c = X_train - mean`, `cov = (X_c.T @ X_c) / (len(X_tr) - 1)`, gọi `np.linalg.eigh(cov)`, đảo ngược thứ tự `[::-1]` và dùng `np.maximum(..., 0.0)` chặn sai số âm nhỏ gần 0. Trả về từ điển `{"mean", "components", "eigenvalues", "explained_variance_ratio"}` với `components` có shape `(k, d)`.

Hàm `pca_fit_svd(X_train, n_components=None)` gọi `_, S, Vt = np.linalg.svd(X_c, full_matrices=False)`, tính `all_eigvals = (S ** 2) / (len(X_tr) - 1)`, `evr = all_eigvals / np.sum(all_eigvals)`, và lấy `Vt[:k]` làm `components`. Bộ test kiểm tra trực tiếp trị riêng và tỷ lệ phương sai của `pca_fit_svd` trùng khớp với `pca_fit_eigh` tới sai số $10^{-9}$.

Hai hàm `pca_transform(X, pca_model)` và `pca_inverse_transform(Z, pca_model)` áp dụng lần lượt `(X - mean) @ components.T` và `Z @ components + mean`.

Hàm `select_n_components(explained_variance_ratio, target_variance=0.80)` tính `np.cumsum` và trả về `int(hits[0] + 1)` của vị trí đầu tiên đạt ngưỡng `target_variance` (nếu tổng không đạt ngưỡng thì trả về `len(explained_variance_ratio)`). Trong bài kiểm thử trên [iris.csv](file:///d:/MachineLearning/week5/iris.csv) đã chuẩn hóa, chọn ngưỡng 0.90 trả về `k = 2`.

Chạy kiểm tra tại PowerShell:

```powershell
d:\MachineLearning\FinalProject\work\.venv\Scripts\python.exe d:\MachineLearning\OnTapThucHanh\Ngay05_Tuan5_PCA\bai_tap_thuc_hanh.py
```

## 6. Các bẫy dễ mất điểm và câu hỏi tự kiểm tra

Năm lỗi hay gặp gồm: quên đảo ngược kết quả của `np.linalg.eigh` (lấy nhầm các trục phương sai nhỏ nhất), dùng `np.linalg.eig` làm kết quả có phần ảo `0j` và không sắp xếp sẵn, quên trừ `mean` của tập Train trong `pca_transform` (hoặc lấy nhầm `mean` của tập Test), nhầm shape của `components` là `(d, k)` thay vì `(k, d)`, và quên `+ 1` trong `np.flatnonzero(cum >= target)[0] + 1`.

Năm câu hỏi tự kiểm tra trước khi xem [dap_an_tham_khao.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay05_Tuan5_PCA/dap_an_tham_khao.py):
1. PCA khác gì với bước chọn cột thủ công (Feature Selection)?
2. Vì sao cần dịch tâm (`X - mean`) trước khi phân rã `svd` hoặc tính $X_c^T X_c$?
3. Chứng minh nhanh công thức $\lambda_i = S_i^2 / (N - 1)$ nối giữa `eigh` và `svd`.
4. Nếu chạy `pca_fit_svd` trên toàn bộ tập dữ liệu trước khi tách tập kiểm thử, kết quả đánh giá bị sai lệch theo hướng nào và vì sao?
5. Khi giữ $k = 2$ thành phần chính trên Iris (4 chiều), tỷ lệ phương sai giữ lại khoảng bao nhiêu phần trăm và phần bỏ đi nói lên điều gì?
