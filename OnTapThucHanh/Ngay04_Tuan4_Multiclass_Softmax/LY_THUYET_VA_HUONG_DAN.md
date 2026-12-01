# Ngày 4 (Tuần 4): Phân loại đa lớp và Softmax Regression (Multinomial Logistic Regression)

Tài liệu gốc trong workspace gồm [K_NN_MultiNomial_LogReg_KHMT_TT_68.pdf](file:///d:/MachineLearning/week4/K_NN_MultiNomial_LogReg_KHMT_TT_68.pdf), [iris.csv](file:///d:/MachineLearning/week4/iris.csv) và [glass.csv](file:///d:/MachineLearning/week4/glass.csv). Ngày hôm nay mở rộng Logistic Regression từ 2 lớp lên $C \ge 3$ lớp bằng hàm Softmax, mã hóa One-Hot cho nhãn bất kỳ (kể cả nhãn nhảy cóc như glass `[1, 2, 3, 5, 6, 7]`), Categorical Cross-Entropy, kiểm tra đạo hàm bằng sai phân hữu hạn và bộ độ đo Macro F1.

## Lịch học 4 đến 5 tiếng

| Chặng | Thời gian | Nội dung thực hiện |
|---|---|---|
| Chặng 1 | 60 phút | Đọc Phần 1, 2, 3: Mã hóa nhãn tổng quát, One-Hot, chứng minh Softmax Stable Trick và công thức gradient $(P - Y)/N$. |
| Chặng 2 | 60 phút | Tự tính tay Softmax trên vector 3 số ở Phần 5 và đối chiếu shape của `W`, `dW`, `b`, `db`. |
| Chặng 3 | 150 phút | Mở [bai_tap_thuc_hanh.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay04_Tuan4_Multiclass_Softmax/bai_tap_thuc_hanh.py), hoàn thành 6 nhóm hàm `# TODO` và vượt qua kiểm tra Gradient Checking đạt 10.0 / 10.0. |
| Chặng 4 | 30 phút | Đối chiếu [dap_an_tham_khao.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay04_Tuan4_Multiclass_Softmax/dap_an_tham_khao.py) và tự trả lời 5 câu hỏi cuối bài. |

## Hiểu nhanh qua chuyện đời thường

Trong một cuộc thi nấu ăn có 3 món dự thi, mỗi giám khảo chấm điểm thô kiểu `(8, 6, 2)`. Để biến ba con số thô đó thành tỷ lệ phần trăm bình chọn có tổng bằng 100%, Softmax đưa điểm số qua hàm mũ $e^z$ rồi chia cho tổng, giúp món nhiều điểm chiếm tỷ lệ vượt trội nhưng vẫn bảo toàn cơ hội cho các món còn lại. Nếu ban tổ chức thưởng đồng đều cả 3 món thêm 1000 điểm thành `(1008, 1006, 1002)`, độ chênh lệch giữa các món không đổi nên tỷ lệ bình chọn giữ nguyên; trừ đi điểm cao nhất trước khi bấm máy tính giúp tránh hiện tượng tràn bộ nhớ `inf`.

Còn với bài toán phân loại nhiều loại kính trong `glass.csv` (nhãn nhảy cóc `[1, 2, 3, 5, 6, 7]`), ta không dùng thẳng các con số này làm giá trị so sánh hơn kém mà biến chúng thành một hàng gồm 6 công tắc bật/tắt (One-Hot): mỗi mẫu chỉ bật duy nhất 1 công tắc bằng `1`, để các loại kính bình đẳng hoàn toàn trước mô hình.

## 1. Mã hóa nhãn bất kỳ và ma trận One-Hot

Trong bài toán $C$ lớp, ta không nên giả sử nhãn lúc nào cũng là số nguyên liên tiếp $0, 1, \dots, C-1$. Nhãn có thể là chữ (`"Setosa"`, `"Versicolor"`, `"Virginica"`) hoặc số nguyên nhảy cóc thiếu số `4` như trong [glass.csv](file:///d:/MachineLearning/week4/glass.csv) (`[1, 2, 3, 5, 6, 7]`). Nếu lấy thẳng giá trị `7` làm chỉ số cột trong mảng 6 cột, chương trình sẽ báo lỗi `IndexError`.

Dùng `np.unique` để chuẩn hóa mọi loại nhãn về chỉ số `0..C-1` đồng thời giữ lại bảng tra ngược `classes`:

```python
classes, y_idx = np.unique(np.asarray(y).ravel(), return_inverse=True)
```

Sau khi có `y_idx` độ dài $N$ (giá trị từ `0` đến `C - 1`), ta tạo ma trận One-Hot $Y \in \{0, 1\}^{N \times C}$, trong đó hàng $i$ chỉ có số `1.0` ở cột `y_idx[i]` và `0.0` ở các cột còn lại:

$$Y_{i, c} = \begin{cases} 1 & \text{nếu mẫu } i \text{ thuộc lớp } c \\ 0 & \text{ngược lại} \end{cases}$$

Khi dự đoán cho một mẫu mới, mô hình tìm chỉ số cột có xác suất lớn nhất `idx = np.argmax(P, axis=1)`, rồi đổi ngược về nhãn gốc của đề bài bằng `classes[idx]`.

## 2. Hàm Softmax và kỹ thuật ổn định số học

Với ma trận đầu vào $X$ shape `(N, d)`, bộ trọng số $W$ shape `(d, C)` và bias $\mathbf{b}$ shape `(C,)`, điểm số thô (logits) của $N$ mẫu trên $C$ lớp là:

$$Z = X W + \mathbf{b} \quad \text{shape } (N, C)$$

Để biến mỗi hàng của $Z$ thành phân phối xác suất (mọi phần tử dương và tổng từng hàng bằng `1.0`), ta áp dụng hàm Softmax:

$$P_{i, c} = \text{softmax}(Z_i)_c = \frac{e^{Z_{i, c}}}{\sum_{k=0}^{C-1} e^{Z_{i, k}}}$$

Nếu một phần tử $Z_{i, c}$ quá lớn (ví dụ $100000$), `np.exp(100000)` tràn thành `inf`, dẫn tới phép chia `inf / inf = nan`. Để tránh tràn số, ta trừ đi giá trị lớn nhất của chính hàng đó $m_i = \max_{k} Z_{i, k}$ trước khi lấy mũ:

$$\frac{e^{Z_{i, c} - m_i}}{\sum_{k=0}^{C-1} e^{Z_{i, k} - m_i}} = \frac{e^{-m_i} e^{Z_{i, c}}}{e^{-m_i} \sum_{k=0}^{C-1} e^{Z_{i, k}}} = \frac{e^{Z_{i, c}}}{\sum_{k=0}^{C-1} e^{Z_{i, k}}}$$

Biểu thức không đổi về mặt toán học, nhưng sau khi trừ $m_i$ thì mọi số mũ đều $\le 0$, nên $e^{Z_{i,c} - m_i} \in (0, 1]$ và mẫu số luôn $\ge 1.0$, không bao giờ bị tràn số hay chia cho `0`.

## 3. Categorical Cross-Entropy, Gradient và Numerical Gradient Checking

Hàm mất mát Categorical Cross-Entropy trên $N$ mẫu có cộng thêm điều chuẩn $L_2$:

$$\mathcal{L}(W, \mathbf{b}) = -\frac{1}{N} \sum_{i=0}^{N-1} \sum_{c=0}^{C-1} Y_{i, c} \ln(P_{i, c}) + \frac{\lambda}{2} \sum_{r, c} W_{r, c}^2$$

Vì mỗi hàng của $Y$ là vector One-Hot chỉ có duy nhất một vị trí bằng `1`, tổng bên trong thực chất lấy $-\ln(P_{i, y_i})$ (xác suất mô hình gán cho đúng lớp thật). Lưu ý phải lấy `-np.sum(Y * np.log(P)) / N` chứ không dùng `np.mean(Y * np.log(P))`, vì `np.mean` sẽ chia thêm cho $C$.

Lấy đạo hàm theo $Z$, $W$ và $\mathbf{b}$:

$$\text{diff} = \frac{\partial \mathcal{L}}{\partial Z} = \frac{P - Y}{N} \quad \text{shape } (N, C)$$

$$\nabla_W \mathcal{L} = X^T \cdot \text{diff} + \lambda W \quad \text{shape } (d, C), \qquad \nabla_{\mathbf{b}} \mathcal{L} = \sum_{i=0}^{N-1} \text{diff}_{i, :} \quad \text{shape } (C,)$$

Với Mini-Batch Gradient Descent, ở mỗi epoch ta xáo trộn tập huấn luyện rồi cắt từng lát `batch_size` mẫu để tính gradient và cập nhật $W \leftarrow W - \eta \nabla_W \mathcal{L}$, $\mathbf{b} \leftarrow \mathbf{b} - \eta \nabla_{\mathbf{b}} \mathcal{L}$.

Để kiểm tra công thức đạo hàm giải tích vừa cài có đúng hay không, dùng phương pháp sai phân hữu hạn (Numerical Gradient Checking) tại từng phần tử $\theta$ với $\epsilon = 10^{-6}$:

$$\frac{\partial \mathcal{L}}{\partial \theta} \approx \frac{\mathcal{L}(\theta + \epsilon) - \mathcal{L}(\theta - \epsilon)}{2\epsilon}$$

Nếu sai lệch tuyệt đối lớn nhất giữa đạo hàm giải tích và đạo hàm số nhỏ hơn $10^{-5}$, công thức gradient đã chính xác.

Lưu ý quy ước: trong notebook Tuần 4 ([NguyenHaiAnh_24001968_week4_knnsoftmax.ipynb](file:///d:/MachineLearning/week4/NguyenHaiAnh_24001968_week4_knnsoftmax.ipynb)), dữ liệu dùng quy ước cột `(d + 1, N)` nên `softmax` tính trên `axis=0` và `predict` dùng `argmax(..., axis=0)`. Trong bài thực hành tự chấm hôm nay, dữ liệu theo quy ước hàng `(N, d)` nên dùng `axis=1` cho `Z` 2D.

## 4. Độ đo đa lớp: Confusion Matrix và Macro Average

Với $C$ lớp đã sắp xếp trong `classes`, ma trận nhầm lẫn `cm` có shape `(C, C)`, trong đó `cm[i, j]` đếm số mẫu có nhãn thật là `classes[i]` nhưng bị đoán thành `classes[j]`. Với từng lớp $c \in \{0, \dots, C - 1\}$:

$$TP_c = \text{cm}[c, c], \qquad FP_c = \sum_{i \ne c} \text{cm}[i, c], \qquad FN_c = \sum_{j \ne c} \text{cm}[c, j]$$

Tính riêng $\text{Precision}_c$, $\text{Recall}_c$ và $F_{1,c}$ cho mỗi lớp (nếu mẫu số bằng `0` thì gán `0.0`), rồi lấy trung bình cộng trên toàn bộ $C$ lớp:

$$\text{Macro Precision} = \frac{1}{C} \sum_{c=0}^{C-1} \text{Precision}_c, \qquad \text{Macro Recall} = \frac{1}{C} \sum_{c=0}^{C-1} \text{Recall}_c, \qquad \text{Macro } F_1 = \frac{1}{C} \sum_{c=0}^{C-1} F_{1, c}$$

Khác với Accuracy có thể bị chi phối bởi lớp chiếm số lượng lớn, Macro F1 đánh giá vai trò của mọi lớp ngang nhau. Giống như dây chuyền sản xuất có 99% sản phẩm đạt chuẩn và 1% sản phẩm lỗi: một người kiểm hàng lười biếng luôn bấm nút "đạt chuẩn" vẫn ghi nhận 99% Accuracy trên giấy, nhưng thực chất bỏ lọt 100% hàng hỏng. Khi tính Macro F1, lớp hàng lỗi chiếm một phần trọng số bằng lớp đạt chuẩn nên gian lận kiểu đó bị tụt điểm ngay lập tức, rất hữu ích với bộ `glass.csv` vốn có vài loại kính chỉ xuất hiện vài mẫu.

## 5. Ví dụ tính tay Softmax ổn định số học

Cho vector logits 3 lớp $\mathbf{z} = [2.0, 1.0, 0.0]$. Trừ đi giá trị lớn nhất $m = 2.0$ được $\mathbf{z}_{\text{shift}} = [0.0, -1.0, -2.0]$. Tính hàm mũ: $e^0 = 1.0$, $e^{-1} \approx 0.3679$, $e^{-2} \approx 0.1353$. Tổng là $1.0 + 0.3679 + 0.1353 = 1.5032$. Chia từng số cho tổng được xác suất $[0.6652, 0.2447, 0.0900]$, tổng bằng đúng `1.0`.

Nếu cho vector logits lớn $\mathbf{z}' = [1002.0, 1001.0, 1000.0]$, trừ đi $m = 1002.0$ vẫn thu được đúng $\mathbf{z}_{\text{shift}} = [0.0, -1.0, -2.0]$ và ra đúng phân phối $[0.6652, 0.2447, 0.0900]$ mà không bị tràn `exp`.

## 6. Bám sát từng hàm trong bài tập thực hành

Bài tập [bai_tap_thuc_hanh.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay04_Tuan4_Multiclass_Softmax/bai_tap_thuc_hanh.py) gồm 6 nhóm hàm:

Hàm `encode_labels(y)` gọi `classes, y_idx = np.unique(np.asarray(y).ravel(), return_inverse=True)` và trả về `(y_idx.astype(np.int64), classes)`. Hàm `one_hot_encode(y_idx, num_classes)` tạo ma trận `0.0` shape `(N, num_classes)` rồi gán `1.0` tại `Y[np.arange(len(idx)), idx]`.

Hàm `softmax_stable(Z)` đặt `ax = 0 if Z_arr.ndim == 1 else 1`, trừ `np.max(Z_arr, axis=ax, keepdims=True)` trước khi gọi `np.exp` và chia cho `np.sum(..., axis=ax, keepdims=True)`. Nhờ `keepdims=True`, hàm chạy được cho cả một vector 1D `(C,)` lẫn ma trận 2D `(N, C)`.

Hàm `categorical_cross_entropy(Y_onehot, P)` chặn `P` bằng `np.clip(..., 1e-15, 1.0)` và trả về `float(-np.sum(Y_arr * np.log(P_clip)) / len(Y_arr))`.

Hàm `softmax_loss_and_grad(X, Y_onehot, W, b, l2=0.0)` tính `P = softmax_stable(X @ W + b)`, cộng thêm `0.5 * l2 * np.sum(W * W)` vào `loss`, tính `diff = (P - Y_onehot) / N`, `dW = X.T @ diff + l2 * W`, `db = np.sum(diff, axis=0)`. Hàm này được test tự động bằng Numerical Gradient Checking.

Hàm `fit_softmax_minibatch` xáo trộn chỉ số bằng `np.random.default_rng(seed).permutation(N)`, cập nhật `W, b` qua từng mini-batch cỡ `batch_size`, rồi lưu `full_loss` cuối mỗi epoch vào `losses`. Hàm `predict_softmax(X, W, b, classes)` lấy `idx = np.argmax(softmax_stable(X @ W + b), axis=1)` và trả về `classes[idx]`. Bộ test kiểm tra trực tiếp trên [iris.csv](file:///d:/MachineLearning/week4/iris.csv) và nhãn nhảy cóc của [glass.csv](file:///d:/MachineLearning/week4/glass.csv).

Hàm `multiclass_macro_metrics(y_true, y_pred)` dựng ma trận nhầm lẫn `cm` shape `(C, C)` cho tập nhãn hợp nhất `classes = np.unique(np.concatenate([yt, yp]))` và tính `accuracy`, `macro_precision`, `macro_recall`, `macro_f1`.

Chạy kiểm tra tại PowerShell:

```powershell
d:\MachineLearning\FinalProject\work\.venv\Scripts\python.exe d:\MachineLearning\OnTapThucHanh\Ngay04_Tuan4_Multiclass_Softmax\bai_tap_thuc_hanh.py
```

## 7. Các bẫy dễ mất điểm và câu hỏi tự kiểm tra

Năm lỗi thường gặp gồm: quên `keepdims=True` trong `np.max` và `np.sum` của `softmax_stable`, không hỗ trợ mảng 1D `(C,)` trong `softmax_stable`, dùng thẳng nhãn `[1, 2, 3, 5, 6, 7]` làm chỉ số cột thay vì qua `encode_labels`, dùng `np.mean` thay vì `-np.sum(...) / N` trong Cross-Entropy, và quên chia `N` hoặc quên `+ l2 * W` trong `softmax_loss_and_grad`.

Năm câu hỏi tự kiểm tra trước khi xem [dap_an_tham_khao.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay04_Tuan4_Multiclass_Softmax/dap_an_tham_khao.py):
1. Vì sao trừ đi giá trị lớn nhất của mỗi hàng trong Softmax chống được tràn số mà vẫn giữ nguyên xác suất đầu ra?
2. Khi dữ liệu có nhãn `[1, 2, 3, 5, 6, 7]` như `glass.csv`, `encode_labels` giải quyết vấn đề gì và đổi ngược lại bằng cách nào?
3. Giải thích kích thước của từng ma trận `X`, `W`, `b`, `P - Y`, `dW`, `db` trong phép tính gradient của Softmax Regression.
4. Numerical Gradient Checking dùng để làm gì và tại sao sai lệch giữa đạo hàm giải tích và đạo hàm số phải rất nhỏ?
5. Khi các lớp mất cân bằng số mẫu, vì sao Macro F1 phản ánh chất lượng mô hình tốt hơn Accuracy?
