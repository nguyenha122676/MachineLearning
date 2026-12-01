# Ngày 1 (Tuần 1): K-NN hồi quy và Hồi quy tuyến tính (Linear Regression)

Tài liệu gốc trong workspace gồm [thuchanh_bai2_K-NN - Linear_Regress.pdf](file:///d:/MachineLearning/Week1/guide/thuchanh_bai2_K-NN%20-%20Linear_Regress.pdf), [SAT_GPA.csv](file:///d:/MachineLearning/Week1/guide/SAT_GPA.csv), [real_estate.csv](file:///d:/MachineLearning/Week1/guide/real_estate.csv), [fuel.txt](file:///d:/MachineLearning/Week1/guide/fuel.txt) và [vidu4_lin_reg.txt](file:///d:/MachineLearning/Week1/guide/vidu4_lin_reg.txt). Mục tiêu của ngày hôm nay là hiểu bài toán dự đoán một con số thực liên tục (như điểm GPA, giá nhà, lượng nhiên liệu, độ dày nội trung mạc NTM) và tự cài đặt toàn bộ cả hai thuật toán bằng NumPy thuần.

## Lịch học 4 đến 5 tiếng

| Chặng | Thời gian | Nội dung thực hiện |
|---|---|---|
| Chặng 1 | 60 phút | Đọc phần lý thuyết bên dưới, tự kiểm tra lại ví dụ tính tay 3 điểm cho K-NN và hồi quy 1 biến. |
| Chặng 2 | 60 phút | Đọc kỹ bảng ánh xạ từ công thức sang từng hàm trong bài thực hành, chú ý shape `(N, d)` và lý do dùng `pinv`. |
| Chặng 3 | 150 phút | Mở [bai_tap_thuc_hanh.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay01_Tuan1_KNN_LinearRegression/bai_tap_thuc_hanh.py), tự viết code cho 6 hàm và chạy kiểm tra đến khi đạt 10.0 / 10.0. |
| Chặng 4 | 30 phút | Đối chiếu code với [dap_an_tham_khao.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay01_Tuan1_KNN_LinearRegression/dap_an_tham_khao.py) và tự trả lời 5 câu hỏi ôn tập cuối bài. |

## Hiểu nhanh qua chuyện đời thường

Bạn muốn định giá một căn phòng trọ mới tìm ở khu Cầu Giấy mà chưa biết chủ nhà có nói thách không. Cách thứ nhất là hỏi giá 5 phòng giống hệt phòng đó ngay cạnh bên (cùng diện tích, cùng gần bến xe buýt) rồi chia trung bình ra mức giá tham khảo. Đó chính là K-NN hồi quy: không cần lập công thức trước, gặp trường hợp nào thì đi tìm những ca giống nhất trong quá khứ để lấy trung bình.

Cách thứ hai là nhìn vào hóa đơn taxi: vừa bước lên xe tốn phí mở cửa $w_0$, sau đó mỗi kilômét đi thêm $x$ trả thêm đơn giá $w_1$, tổng tiền ước lượng thành đường thẳng $\hat{y} = w_0 + w_1 x$. Linear Regression đi tìm cặp $(w_0, w_1)$ khớp nhất với dữ liệu cũ để từ nay có số kilômét là tính ngay ra tiền, không cần giữ lại toàn bộ lịch sử chuyến xe trong đầu.

## 1. Quy ước dữ liệu của bài toán hồi quy

Trong học máy có giám sát, tập huấn luyện gồm $N$ quan sát $\mathcal{D} = \{(\mathbf{x}_1, y_1), \dots, (\mathbf{x}_N, y_N)\}$. Đầu vào là ma trận $X$ có shape `(N, d)`, nghĩa là $N$ hàng tương ứng $N$ mẫu và $d$ cột tương ứng $d$ đặc trưng. Đầu ra là vector $\mathbf{y}$ có shape `(N,)`, mỗi phần tử là một số thực liên tục ($y_i \in \mathbb{R}$).

Hai mô hình của Tuần 1 giải bài toán này theo hai cách khác nhau. K-NN giữ nguyên toàn bộ dữ liệu cũ trong bộ nhớ, khi có mẫu mới mới đi đo khoảng cách tới các hàng xóm gần nhất. Linear Regression giả sử sẵn quan hệ tuyến tính giữa $X$ và $\mathbf{y}$, tìm một bộ trọng số $\mathbf{w}$ duy nhất rồi dùng bộ số đó để dự đoán cho mọi điểm mới.

## 2. K-NN cho bài toán hồi quy

Khi cần đoán giá trị cho một điểm mới $\mathbf{x}_q \in \mathbb{R}^d$, thuật toán thực hiện 3 bước.

Trước hết, tính khoảng cách Euclid (chuẩn $L_2$) từ $\mathbf{x}_q$ tới từng mẫu $\mathbf{x}_i$ trong tập huấn luyện:

$$d(\mathbf{x}_q, \mathbf{x}_i) = \|\mathbf{x}_i - \mathbf{x}_q\|_2 = \sqrt{\sum_{j=1}^{d} (x_{i,j} - x_{q,j})^2}$$

Tiếp theo, sắp xếp khoảng cách tăng dần để lấy tập $\mathcal{N}_K(\mathbf{x}_q)$ gồm chỉ số của $K$ mẫu gần $\mathbf{x}_q$ nhất. Cuối cùng, lấy trung bình cộng nhãn thực tế của $K$ mẫu đó:

$$\hat{y} = \frac{1}{K} \sum_{i \in \mathcal{N}_K(\mathbf{x}_q)} y_i$$

Do cơ chế không tính sẵn mô hình khi huấn luyện mà chỉ tính khoảng cách khi có truy vấn, K-NN được gọi là học lười (lazy learning). Ngoài ra, vì $\hat{y}$ là trung bình cộng các nhãn cũ nên K-NN không bao giờ ngoại suy vượt ra ngoài tập huấn luyện:

$$\min(y_{\text{train}}) \le \hat{y} \le \max(y_{\text{train}})$$

Khi các đặc trưng chênh lệch thang đo quá lớn (ví dụ diện tích từ 50 đến 300 m² còn số phòng ngủ từ 1 đến 5), khoảng cách Euclid sẽ bị cột có giá trị lớn chi phối hoàn toàn, nên trên dữ liệu đa chiều nhiều đơn vị khác nhau cần chuẩn hóa trước khi dùng K-NN.

## 3. Hồi quy tuyến tính (Linear Regression)

### Trường hợp 1 biến đầu vào (như bài `SAT_GPA.csv`)

Mô hình giả định đường thẳng $\hat{y} = w_0 + w_1 x$. Để đo mức độ liên hệ tuyến tính giữa hai biến $x$ và $y$, giáo trình dùng hệ số tương quan Pearson:

$$r = \frac{\sum_{i=1}^{N} (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_{i=1}^{N} (x_i - \bar{x})^2} \sqrt{\sum_{i=1}^{N} (y_i - \bar{y})^2}}$$

Nói theo chuyện học hành, số giờ tự học và điểm thi thường cùng tăng nên $r > 0$; số buổi cúp học và điểm thi đi ngược chiều nhau nên $r < 0$; còn cỡ giày với điểm Toán chẳng liên quan gì nên $r \approx 0$.

Nghiệm bình phương tối thiểu cho mô hình 1 biến là:

$$w_1 = \frac{\sum_{i=1}^{N} (x_i - \bar{x})(y_i - \bar{y})}{\sum_{i=1}^{N} (x_i - \bar{x})^2}, \qquad w_0 = \bar{y} - w_1 \bar{x}$$

### Trường hợp đa biến tổng quát (như `fuel.txt` và `real_estate.csv`)

Với $d$ đặc trưng, mô hình có dạng:

$$\hat{y} = w_0 + w_1 x_1 + w_2 x_2 + \dots + w_d x_d$$

Để viết gọn hệ số chặn $w_0$ vào chung phép nhân ma trận, ta chèn thêm một cột toàn số `1.0` vào bên trái ma trận $X$ để tạo thành ma trận mở rộng $X_{\text{bar}}$ có shape `(N, d + 1)`:

$$X_{\text{bar}} = \begin{bmatrix} 1 & x_{1,1} & \dots & x_{1,d} \\ \vdots & \vdots & \ddots & \vdots \\ 1 & x_{N,1} & \dots & x_{N,d} \end{bmatrix}, \qquad \mathbf{w} = \begin{bmatrix} w_0 \\ w_1 \\ \vdots \\ w_d \end{bmatrix} \implies \hat{\mathbf{y}} = X_{\text{bar}}\mathbf{w}$$

Ta tìm $\mathbf{w}$ sao cho tổng bình phương sai số (RSS) nhỏ nhất:

$$\text{RSS}(\mathbf{w}) = \sum_{i=1}^{N} (y_i - \hat{y}_i)^2 = \|X_{\text{bar}}\mathbf{w} - \mathbf{y}\|_2^2 = (X_{\text{bar}}\mathbf{w} - \mathbf{y})^T (X_{\text{bar}}\mathbf{w} - \mathbf{y})$$

Lấy đạo hàm theo vector $\mathbf{w}$ và đặt bằng $\mathbf{0}$:

$$\nabla_{\mathbf{w}}\text{RSS}(\mathbf{w}) = 2 X_{\text{bar}}^T (X_{\text{bar}}\mathbf{w} - \mathbf{y}) = \mathbf{0} \implies X_{\text{bar}}^T X_{\text{bar}} \mathbf{w} = X_{\text{bar}}^T \mathbf{y}$$

Đây là phương trình chuẩn (Normal Equation). Khi $X_{\text{bar}}^T X_{\text{bar}}$ khả nghịch, nghiệm là $\mathbf{w}^* = (X_{\text{bar}}^T X_{\text{bar}})^{-1} X_{\text{bar}}^T \mathbf{y}$. Nếu hai cột đặc trưng tỷ lệ tuyến tính với nhau (đa cộng tuyến, chẳng hạn một cột đo bằng mét và một cột đo bằng centimet), ma trận $X_{\text{bar}}^T X_{\text{bar}}$ suy biến và `np.linalg.inv` sẽ báo lỗi `Singular matrix`. Thay bằng giả nghịch đảo Moore-Penrose (`np.linalg.pinv`) giải được cả trường hợp suy biến:

$$\mathbf{w}^* = (X_{\text{bar}}^T X_{\text{bar}})^+ X_{\text{bar}}^T \mathbf{y}$$

## 4. Các độ đo đánh giá hồi quy

Gọi $e_i = y_i - \hat{y}_i$ là phần dư (sai số) tại mẫu thứ $i$ và $\bar{y} = \frac{1}{N}\sum_{i=1}^N y_i$. Với giá nhà thật (`real_estate.csv`), hai căn cùng diện tích vẫn bán lệch nhau vài trăm triệu vì hướng ban công hay nội thất khác nhau; độ chênh giữa giá giao dịch thật và đường thẳng dự đoán chính là $e_i$, và OLS chọn đường thẳng sao cho tổng bình phương các độ chênh đó nhỏ nhất:

$$\text{RSS} = \sum_{i=1}^{N} (y_i - \hat{y}_i)^2, \qquad \text{MSE} = \frac{1}{N} \sum_{i=1}^{N} (y_i - \hat{y}_i)^2, \qquad \text{RMSE} = \sqrt{\text{MSE}}$$

$$\text{MAE} = \frac{1}{N} \sum_{i=1}^{N} |y_i - \hat{y}_i|, \qquad R^2 = 1 - \frac{\sum_{i=1}^{N} (y_i - \hat{y}_i)^2}{\sum_{i=1}^{N} (y_i - \bar{y})^2}$$

MSE và RMSE bình phương sai số nên phạt nặng những điểm lệch nhiều, giống như một căn biệt thự ghi nhầm giá làm lệch cả phép đo; còn MAE dùng trị tuyệt đối nên ít bị kéo lệch bởi ngoại lai. Hệ số $R^2$ so công thức dự đoán với cách đoán nhắm mắt lấy giá trung bình $\bar{y}$ của cả khu: $R^2 = 1$ khi đoán trúng hết, $R^2 = 0.6$ nghĩa là mô hình giải thích được 60% mức chênh lệch giá so với đoán trung bình, và $R^2 < 0$ khi đoán còn tệ hơn lấy trung bình. Trong bài tập thực hành B.4 (`vidu4_lin_reg.txt`), giảng viên còn kiểm tra kỳ vọng $\frac{1}{N}\sum e_i$ (nếu mô hình có hệ số chặn $w_0$, kỳ vọng phần dư trên tập huấn luyện xấp xỉ $0$) và phương sai phần dư $\frac{1}{N}\sum (e_i - \bar{e})^2$.

## 5. Ví dụ tính tay với 3 điểm dữ liệu

Cho tập huấn luyện gồm 3 điểm 1 chiều: $(x_1=1, y_1=3)$, $(x_2=2, y_2=5)$, $(x_3=3, y_3=7)$. Cần dự đoán tại $x_q = 2.5$.

Với K-NN hồi quy ($K = 2$), khoảng cách từ $x_q = 2.5$ tới 3 điểm là $|1 - 2.5| = 1.5$, $|2 - 2.5| = 0.5$, $|3 - 2.5| = 0.5$. Hai láng giềng gần nhất là $x_2$ và $x_3$, nên $\hat{y}_{\text{KNN}} = \frac{5 + 7}{2} = 6.0$. Nếu hỏi tại $x_q = 10$, hai láng giềng gần nhất vẫn là $x_2, x_3$, kết quả vẫn bị chặn ở $6.0$.

Với Linear Regression 1 biến, ta có $\bar{x} = 2$, $\bar{y} = 5$:

$$w_1 = \frac{(1-2)(3-5) + (2-2)(5-5) + (3-2)(7-5)}{(1-2)^2 + (2-2)^2 + (3-2)^2} = \frac{2 + 0 + 2}{1 + 0 + 1} = 2.0$$

$$w_0 = 5 - 2.0 \times 2 = 1.0 \implies \hat{y} = 1.0 + 2.0 x$$

Thay $x_q = 2.5$ cho $\hat{y}_{\text{OLS}} = 1.0 + 2.0 \times 2.5 = 6.0$; thay $x_q = 10$ cho $\hat{y}_{\text{OLS}} = 21.0$ vì đường thẳng ngoại suy được theo xu hướng.

## 6. Bám sát từng hàm trong bài tập thực hành

Bài tập trong [bai_tap_thuc_hanh.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay01_Tuan1_KNN_LinearRegression/bai_tap_thuc_hanh.py) chia quy trình trên thành 6 hàm theo đúng quy ước hàng `(N, d)` (nếu đọc notebook cũ dùng quy ước cột `(d, N)`, bạn chỉ cần nhớ các ma trận trong bài thực hành này đã được chuyển sẵn thành mỗi hàng là một mẫu).

Hàm `add_bias_column(X)` nhận mảng 1D `(N,)` hoặc 2D `(N, d)` và trả về mảng `float64` shape `(N, d + 1)`. Khi `X.ndim == 1`, phải gọi `arr = arr.reshape(-1, 1)` trước khi ghép `np.ones((arr.shape[0], 1), dtype=np.float64)` vào bên trái bằng `np.hstack`.

Hàm `euclidean_distances(X_train, x_query)` nhận `X_train` shape `(N, d)` hoặc `(N,)` và một điểm `x_query` shape `(d,)` hoặc một số thực. Đưa `X_train` về 2D `(N, d)` và `x_query` về shape `(1, -1)` để phép trừ `X_arr - q_arr` tự broadcast dọc theo $N$ hàng, rồi gọi `np.linalg.norm(X_arr - q_arr, axis=1)` trả về mảng 1D `(N,)`.

Hàm `knn_regress_predict(X_train, y_train, X_test, k)` kiểm tra `1 <= k <= len(X_tr)` (ngoài khoảng thì `raise ValueError`). Với từng hàng `x_q` trong `X_test`, gọi `euclidean_distances(X_tr, x_q)`, lấy `nearest_idx = np.argsort(dists)[:k]` và gán `np.mean(y_tr[nearest_idx])`. Đầu ra luôn là mảng 1D `(M,)`.

Hàm `fit_linear_regression_ols(X_train, y_train)` gọi `Xb = add_bias_column(X_train)` rồi tính `np.linalg.pinv(Xb.T @ Xb) @ Xb.T @ y_arr`, trả về vector trọng số 1D shape `(d + 1,)`. Trong test có trường hợp cột 2 bằng 2 lần cột 1 để kiểm tra bạn có dùng `pinv` hay không.

Hàm `predict_linear_regression(X, w)` gọi `add_bias_column(X) @ np.asarray(w, dtype=np.float64).ravel()` để ra mảng 1D `(N,)`.

Hàm `regression_metrics(y_true, y_pred)` tính `err = yt - yp` và trả về từ điển gồm 5 khóa kiểu `float`: `"rss"`, `"mse"`, `"rmse"`, `"mae"`, `"r2"`. Nếu `ss_tot = np.sum((yt - np.mean(yt)) ** 2)` bằng `0.0`, trả về `1.0` nếu `rss == 0.0`, ngược lại `0.0`.

Chạy kiểm tra bài làm tại PowerShell:

```powershell
d:\MachineLearning\FinalProject\work\.venv\Scripts\python.exe d:\MachineLearning\OnTapThucHanh\Ngay01_Tuan1_KNN_LinearRegression\bai_tap_thuc_hanh.py
```

Bộ test tự động kiểm tra từng hàm trên dữ liệu nhỏ trước, rồi chạy trên dữ liệu thật [SAT_GPA.csv](file:///d:/MachineLearning/Week1/guide/SAT_GPA.csv) (64 mẫu train, 20 mẫu test, `k=8`) và [real_estate.csv](file:///d:/MachineLearning/Week1/guide/real_estate.csv) (350 mẫu train, 64 mẫu test, bỏ cột `No` ở vị trí 0).

## 7. Các bẫy dễ mất điểm và câu hỏi tự kiểm tra

Khi code, năm lỗi hay gặp nhất là quên `reshape(-1, 1)` khi `X` là mảng 1D (khiến `np.hstack` báo lỗi lệch chiều), dùng `np.linalg.inv` thay vì `np.linalg.pinv` (crash khi gặp dữ liệu đa cộng tuyến), truyền `axis=0` thay vì `axis=1` vào `np.linalg.norm`, trả về một số đơn thay vì mảng shape `(1,)` khi `X_test` chỉ có 1 dòng, và quên xử lý mẫu số bằng `0` khi tính `r2`.

Để kiểm tra mình đã hiểu lý thuyết chưa, hãy tự trả lời năm câu hỏi sau trước khi xem đáp án trong [dap_an_tham_khao.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay01_Tuan1_KNN_LinearRegression/dap_an_tham_khao.py):
1. Vì sao K-NN không ngoại suy được giá trị mới nằm ngoài $[\min(y_{\text{train}}), \max(y_{\text{train}})]$?
2. Nếu cột $x_1$ đo bằng mét (10 đến 100) và cột $x_2$ đo bằng kilomet (0.01 đến 0.1), mô hình nào bị ảnh hưởng nặng hơn giữa K-NN và Linear Regression OLS, vì sao?
3. Trong vector $\mathbf{w} = [w_0, w_1, \dots, w_d]^T$, $w_0$ và $w_j$ có ý nghĩa hình học gì và tại sao phải thêm cột số `1.0` vào `X_bar`?
4. Khi nào $X_{\text{bar}}^T X_{\text{bar}}$ không khả nghịch và `np.linalg.pinv` giải quyết việc đó như thế nào?
5. Vì sao `MAE` ít nhạy cảm với điểm ngoại lai hơn `MSE` và `RMSE`?
