# Ngày 6 (Tuần 6): Phân tích phân biệt tuyến tính (LDA)

Tài liệu gốc trong workspace gồm [thuchanh_bai5_LDA_KHDL_TT.pdf](file:///d:/MachineLearning/week6/thuchanh_bai5_LDA_KHDL_TT.pdf), [NguyenHaiAnh_24001968_week6_lda.ipynb](file:///d:/MachineLearning/week6/NguyenHaiAnh_24001968_week6_lda.ipynb) và [iris.csv](file:///d:/MachineLearning/week6/iris.csv). Ngày hôm nay giải thích thuật toán giảm chiều có giám sát LDA (Linear Discriminant Analysis), cách xây dựng hai ma trận phân tán $S_W$ và $S_B$, lý do số chiều tối đa bị giới hạn ở $C - 1$, và cách tự cài đặt hoàn chỉnh bằng NumPy thuần.

## Lịch học 4 đến 5 tiếng

| Chặng | Thời gian | Nội dung thực hiện |
|---|---|---|
| Chặng 1 | 60 phút | Đọc Phần 1 và Phần 2: So sánh mục tiêu của LDA với PCA, công thức $S_W$, $S_B$ và bài toán trị riêng. |
| Chặng 2 | 60 phút | Tự tính tay ví dụ 4 điểm trong Phần 4 để hiểu từng con số của $S_W$, $S_B$ và tỷ số Fisher. |
| Chặng 3 | 150 phút | Mở [bai_tap_thuc_hanh.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay06_Tuan6_LDA/bai_tap_thuc_hanh.py), hoàn thành 6 hàm `# TODO` và kiểm tra đạt 10.0 / 10.0. |
| Chặng 4 | 30 phút | Đối chiếu [dap_an_tham_khao.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay06_Tuan6_LDA/dap_an_tham_khao.py) và tự trả lời 5 câu hỏi cuối bài. |

## Hiểu nhanh qua chuyện đời thường

Hai lớp học sinh xếp thành hai hàng dọc dài sát cạnh nhau ở sân trường. Một người chụp ảnh không biết ai thuộc lớp nào (giống PCA) nhìn thấy đám đông kéo dài dọc theo hàng nên đặt máy chụp từ bên hông để lấy toàn bộ chiều dài; kết quả hai lớp đứng chồng lấp lên nhau không phân biệt nổi. Giáo viên chủ nhiệm biết rõ danh sách lớp (giống LDA) lại chọn đứng vuông góc nhìn từ đầu hàng tới: tuy độ dài hàng bị thu hẹp lại, nhưng hai lớp tách hẳn thành hai cụm trái phải rõ rệt.

Trong một hội trường chia nhiều đội thảo luận, bức tranh rõ ràng nhất đạt được khi hai điều xảy ra cùng lúc: thành viên cùng một đội ngồi co cụm sát nhau ($S_W$ nhỏ) và khoảng cách giữa các đội ngồi cách xa nhau ($S_B$ lớn). Tỷ số Fisher $S_B / S_W$ chính là thước đo cho sự tách bạch đó.

## 1. Tại sao đã có PCA lại cần thêm LDA

PCA ở Ngày 5 là phương pháp không giám sát: chỉ nhìn ma trận $X$ mà không nhìn nhãn $y$. Nếu hai lớp dữ liệu tạo thành hai dải dài song song nằm sát nhau, phương sai lớn nhất nằm dọc theo chiều dài hai dải. Khi PCA chiếu xuống 1 chiều dọc theo trục phương sai lớn nhất đó, hai lớp bị chồng đè hoàn toàn lên nhau.

LDA là phương pháp giảm chiều có giám sát (dùng cả $X$ và nhãn $y$). Thay vì giữ phương sai tổng thể, LDA tìm các trục chiếu $\mathbf{w}$ thỏa mãn đồng thời hai mục tiêu:
1. Tâm của các lớp sau khi chiếu nằm cách nhau càng xa càng tốt.
2. Các điểm trong cùng một lớp tụ lại quanh tâm lớp càng gọn càng tốt.

## 2. Hai ma trận phân tán $S_W$, $S_B$ và bài toán trị riêng

Cho dữ liệu huấn luyện $X$ shape `(N, d)` và nhãn $y$ gồm $C$ lớp. Gọi $\boldsymbol{\mu} = \frac{1}{N}\sum_{i=1}^N \mathbf{x}_i$ là trung bình toàn cục, $N_c$ là số mẫu lớp $c$, và $\boldsymbol{\mu}_c$ là trung bình riêng của lớp $c$ (tất cả vector trung bình đều có shape `(d,)`).

### Ma trận phân tán nội lớp $S_W$ (Within-class scatter)

$S_W$ đo tổng độ phân tán của các điểm xung quanh tâm lớp của chính chúng:

$$S_W = \sum_{c=1}^{C} \sum_{\mathbf{x}_i \in \text{lớp } c} (\mathbf{x}_i - \boldsymbol{\mu}_c)(\mathbf{x}_i - \boldsymbol{\mu}_c)^T = \sum_{c=1}^{C} (X_c - \boldsymbol{\mu}_c)^T (X_c - \boldsymbol{\mu}_c)$$

Ma trận $S_W$ có shape `(d, d)` và đối xứng.

### Ma trận phân tán liên lớp $S_B$ (Between-class scatter)

$S_B$ đo độ tách biệt giữa tâm từng lớp $\boldsymbol{\mu}_c$ với tâm chung $\boldsymbol{\mu}$, có trọng số theo kích thước lớp $N_c$:

$$S_B = \sum_{c=1}^{C} N_c (\boldsymbol{\mu}_c - \boldsymbol{\mu})(\boldsymbol{\mu}_c - \boldsymbol{\mu})^T$$

Trong NumPy, khi `diff = mu_c - overall_mean` là mảng 1D shape `(d,)`, phép nhân `diff @ diff.T` trả về một con số vô hướng thay vì ma trận `(d, d)`. Cần viết `np.outer(diff, diff)` hoặc `diff.reshape(-1, 1) @ diff.reshape(1, -1)` để tạo đúng ma trận `(d, d)`.

### Tối ưu hóa tiêu chuẩn Fisher và giới hạn số chiều $C - 1$

Với 1 hướng chiếu $\mathbf{w} \in \mathbb{R}^d$, tỷ số phân tách Fisher (thương số Rayleigh) là:

$$J(\mathbf{w}) = \frac{\mathbf{w}^T S_B \mathbf{w}}{\mathbf{w}^T S_W \mathbf{w}}$$

Lấy đạo hàm theo $\mathbf{w}$ và đặt bằng $\mathbf{0}$ đưa về bài toán trị riêng tổng quát $S_B \mathbf{w} = \lambda S_W \mathbf{w}$, tức là:

$$(S_W + \epsilon I)^{-1} S_B \mathbf{w} = \lambda \mathbf{w}$$

Số hạng chính quy hóa $\epsilon I$ (chẳng hạn $\epsilon = 10^{-6}$) cộng vào đường chéo của $S_W$ giúp tránh lỗi `Singular matrix` khi số chiều $d$ lớn hơn số mẫu $N$ (như dữ liệu Parkinson 754 chiều) hoặc khi các đặc trưng tương quan tuyến tính.

Riêng trường hợp có đúng 2 lớp ($C = 2$), vì $S_B \mathbf{w}$ luôn cùng phương với $(\boldsymbol{\mu}_2 - \boldsymbol{\mu}_1)$, nghiệm rút gọn không cần giải trị riêng là:

$$\mathbf{w}^* \propto S_W^{-1}(\boldsymbol{\mu}_2 - \boldsymbol{\mu}_1)$$

Trong trường hợp tổng quát $C$ lớp, ta cần lưu ý một giới hạn quan trọng: số chiều chiếu LDA tối đa giữ được là $k \le \min(d, C - 1)$. Hình dung trực quan: nối tâm của 2 đội chỉ tạo ra tối đa 1 đường thẳng (1 chiều), nối tâm của 3 loài hoa trong `iris.csv` chỉ căng ra tối đa 1 mặt phẳng (2 chiều), nên không thể có quá $C - 1$ trục phân biệt mới. Về mặt đại số, tổng có trọng số $\sum_{c=1}^C N_c(\boldsymbol{\mu}_c - \boldsymbol{\mu}) = \mathbf{0}$, nên trong $C$ vector $(\boldsymbol{\mu}_c - \boldsymbol{\mu})$ chỉ có tối đa $C - 1$ vector độc lập tuyến tính và hạng của $S_B$ tối đa bằng $C - 1$.

Ma trận $(S_W + \epsilon I)^{-1} S_B$ nói chung không đối xứng nên phải dùng `np.linalg.eig` (không dùng `eigh`). Kết quả trả về của `eig` có kiểu số phức `complex128` và chưa sắp xếp thứ tự, vì vậy cần lấy phần thực `.real`, sắp giảm dần theo trị riêng rồi chuẩn hóa từng cột của $W$ về chuẩn $L_2$ bằng `1.0`.

Để đo trực tiếp chất lượng tách lớp trên trục chiếu 1D $z$ trong bài toán 2 lớp, dùng tỷ số Fisher 1D:

$$J_{\text{1D}} = \frac{(\mu_1 - \mu_2)^2}{\sigma_1^2 + \sigma_2^2}$$

## 3. Ví dụ tính tay $S_W$, $S_B$ trên 4 điểm 2D

Cho 4 điểm thuộc 2 lớp:
- Lớp 0: $(0, 0)$ và $(0, 2)$, nên $N_0 = 2$ và $\boldsymbol{\mu}_0 = [0, 1]$.
- Lớp 1: $(4, 0)$ và $(4, 2)$, nên $N_1 = 2$ và $\boldsymbol{\mu}_1 = [4, 1]$.

Trung bình toàn cục là $\boldsymbol{\mu} = [2, 1]$.

Tính $S_W$: trừ tâm từng lớp được $X_0 - \boldsymbol{\mu}_0 = [[0, -1], [0, 1]]$ và $X_1 - \boldsymbol{\mu}_1 = [[0, -1], [0, 1]]$. Cộng lại:

$$S_W = \begin{bmatrix} 0 & 0 \\ 0 & 2 \end{bmatrix} + \begin{bmatrix} 0 & 0 \\ 0 & 2 \end{bmatrix} = \begin{bmatrix} 0 & 0 \\ 0 & 4 \end{bmatrix}$$

Tính $S_B$: với $\boldsymbol{\mu}_0 - \boldsymbol{\mu} = [-2, 0]$ và $\boldsymbol{\mu}_1 - \boldsymbol{\mu} = [2, 0]$:

$$S_B = 2 \begin{bmatrix} 4 & 0 \\ 0 & 0 \end{bmatrix} + 2 \begin{bmatrix} 4 & 0 \\ 0 & 0 \end{bmatrix} = \begin{bmatrix} 16 & 0 \\ 0 & 0 \end{bmatrix}$$

Ma trận $(S_W + 10^{-6}I)^{-1} S_B$ có phần tử $(0, 0)$ bằng $1.6 \times 10^7$ và các phần tử còn lại bằng `0`. Vector riêng ứng với trị riêng lớn nhất là $\mathbf{w}_1 = [1, 0]^T$, tức là LDA chọn trục hoành để tách hai lớp `x = 0` và `x = 4`, bỏ qua hoàn toàn độ biến thiên theo trục tung.

## 4. Bám sát từng hàm trong bài tập thực hành

Bài tập [bai_tap_thuc_hanh.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay06_Tuan6_LDA/bai_tap_thuc_hanh.py) tách thuật toán LDA thành 6 hàm:

Hàm `compute_class_means(X, y)` trả về `(classes, overall_mean, class_means, class_counts)`, với `classes = np.unique(y_arr)` và `class_means` shape `(C, d)`.

Hàm `compute_scatter_within(X, y)` cộng dồn `(X_c - class_means[i]).T @ (X_c - class_means[i])` cho từng lớp vào ma trận `S_W` shape `(d, d)`.

Hàm `compute_scatter_between(X, y)` cộng dồn `class_counts[i] * np.outer(diff, diff)` với `diff = class_means[i] - overall_mean` vào ma trận `S_B` shape `(d, d)`.

Hàm `lda_fit(X_train, y_train, n_components=None, reg=1e-6)` kiểm tra giới hạn `max_k = min(d, C - 1)`; nếu người gọi truyền `n_components` vượt quá `max_k` thì `raise ValueError`. Tiếp theo giải `np.linalg.eig(np.linalg.inv(S_W + reg * np.eye(d)) @ S_B)`, lấy `.real`, sắp giảm dần theo `eigvals`, lấy `k` cột đầu và chia mỗi cột cho `np.linalg.norm(W[:, j])` để chuẩn độ dài bằng `1.0`. Trả về `(W, eigvals_k)` với `W` shape `(d, k)`.

Hàm `lda_transform(X, W)` tính phép chiếu `X @ W` (chú ý LDA không trừ `mean` trong phép chiếu, khác với PCA).

Hàm `fisher_ratio_2class(z_1d, y)` tính $\frac{(\mu_1 - \mu_2)^2}{\sigma_1^2 + \sigma_2^2}$ với `np.var(..., ddof=0)`. Trong bài test số 6, với hai dải song song kéo dài dọc trục $x$ nhưng phân tách theo trục $y$, tỷ số Fisher của hướng LDA 1D vượt trội hơn hẳn hướng PC1 của PCA.

Chạy kiểm tra tại PowerShell:

```powershell
d:\MachineLearning\FinalProject\work\.venv\Scripts\python.exe d:\MachineLearning\OnTapThucHanh\Ngay06_Tuan6_LDA\bai_tap_thuc_hanh.py
```

## 5. Các bẫy dễ mất điểm và câu hỏi tự kiểm tra

Năm lỗi thường gặp gồm: dùng `np.linalg.eigh` hoặc quên lấy `.real` và sắp xếp lại kết quả của `np.linalg.eig`, quên nhân $N_c$ trong `compute_scatter_between`, dùng `diff @ diff.T` trên vector 1D thay cho `np.outer(diff, diff)`, không kiểm tra điều kiện $1 \le k \le \min(d, C - 1)$, và quên chuẩn hóa các cột của `W` về chuẩn `1.0`.

Năm câu hỏi tự kiểm tra trước khi xem [dap_an_tham_khao.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay06_Tuan6_LDA/dap_an_tham_khao.py):
1. Nếu dữ liệu gồm 2 dải song song kéo dài theo trục $x$ và tách nhau theo trục $y$, vì sao PCA và LDA cho hai hướng chiếu vuông góc nhau?
2. Chứng minh vì sao hạng của $S_B$ không vượt quá $C - 1$.
3. Vai trò của số hạng `reg * np.eye(d)` khi tính nghịch đảo của $S_W$ là gì?
4. Vì sao trong `lda_fit` phải dùng `np.linalg.eig` mà không dùng được `np.linalg.eigh` như trong PCA?
5. So sánh mục tiêu, tính có giám sát/không giám sát và số chiều đầu ra tối đa giữa PCA và LDA.
