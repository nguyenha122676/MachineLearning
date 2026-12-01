# Ngày 2 (Tuần 2 và 2B): Naive Bayes (Gaussian, Bernoulli, Multinomial)

Tài liệu gốc trong workspace gồm [thuchanh_bai1_NaiveBayes.pdf](file:///d:/MachineLearning/Week2/thuchanh_bai1_NaiveBayes.pdf), [thuchanh_so1B_NayveBayes.pdf](file:///d:/MachineLearning/week2b/thuchanh_so1B_NayveBayes.pdf), [iris.csv](file:///d:/MachineLearning/Week2/iris.csv), [breast-cancer-wisconsin.data](file:///d:/MachineLearning/Week2/breast-cancer-wisconsin.data), [bernoulli_nb_symptoms.csv](file:///d:/MachineLearning/Week2/bernoulli_nb_symptoms.csv) và [multinomial_nb_orders.csv](file:///d:/MachineLearning/Week2/multinomial_nb_orders.csv). Ngày hôm nay tập trung vào mô hình phân loại xác suất Naive Bayes và cách tự cài đặt hoàn chỉnh cả 3 biến thể chỉ với NumPy thuần.

## Lịch học 4 đến 5 tiếng

| Chặng | Thời gian | Nội dung thực hiện |
|---|---|---|
| Chặng 1 | 60 phút | Đọc Phần 1 và Phần 2: Định lý Bayes, giả thiết độc lập, log-trick và làm trơn Laplace. |
| Chặng 2 | 60 phút | Tự tính tay ví dụ Bắc Nam (`D1..D4` train, đoán `D5`) cho Multinomial và Bernoulli NB, rồi đọc Phần 4 đối chiếu từng hàm code. |
| Chặng 3 | 150 phút | Mở [bai_tap_thuc_hanh.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay02_Tuan2_NaiveBayes/bai_tap_thuc_hanh.py), hoàn thành 6 phần `# TODO` và chạy kiểm tra đến khi đạt 10.0 / 10.0. |
| Chặng 4 | 30 phút | So sánh bài làm với [dap_an_tham_khao.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay02_Tuan2_NaiveBayes/dap_an_tham_khao.py) và tự trả lời 5 câu hỏi cuối bài. |

## Hiểu nhanh qua chuyện đời thường

Một bệnh nhân vào phòng khám với triệu chứng ho và sốt nhẹ. Trước khi nghe tim phổi, bác sĩ đã có sẵn kinh nghiệm về độ phổ biến của từng bệnh trong mùa này: cảm cúm rất hay gặp, còn viêm phổi hiếm gặp hơn nhiều (đó là Prior). Sau đó bác sĩ đối chiếu xem nếu mắc cảm cúm thì khả năng xuất hiện ho và sốt là bao nhiêu (đó là Likelihood). Gộp hai nguồn thông tin đó lại sẽ ra xác suất bệnh nhân thực sự đang mắc bệnh gì (Posterior).

Chữ "ngây thơ" (Naive) nghĩa là tạm coi hai triệu chứng ho và sốt xuất hiện độc lập khi đã biết bệnh, dù thực tế chúng hay đi chung. Trong đời sống, giả thiết hơi đơn giản này lại cho kết quả rất tốt ở cả ba tình huống: đo chỉ số liên tục như chiều cao, nhiệt độ cơ thể (Gaussian); kiểm tra có hoặc không như email có chứa chữ "trúng thưởng" hay không (Bernoulli); và đếm tần suất lặp lại của từ "bàn thắng" hay "cổ phiếu" trong bài báo (Multinomial).

## 1. Định lý Bayes, quy tắc MAP và giả thiết độc lập

Bài toán phân loại yêu cầu dự đoán nhãn rời rạc $y \in \{c_1, \dots, c_C\}$ từ vector đặc trưng $\mathbf{x} = (x_1, x_2, \dots, x_d)$. Naive Bayes là mô hình sinh (generative model): thay vì vẽ thẳng ranh giới phân tách, nó học xem dữ liệu của từng lớp phân bố ra sao rồi dùng Định lý Bayes để suy ngược lại xác suất hậu nghiệm:

$$P(y = c \mid \mathbf{x}) = \frac{P(y = c) \cdot P(\mathbf{x} \mid y = c)}{P(\mathbf{x})}$$

Trong công thức này có bốn thành phần:
1. $P(y = c)$ (Prior, xác suất tiên nghiệm): tỷ lệ xuất hiện của lớp $c$ trong tập huấn luyện, ước lượng bằng $\frac{N_c}{N}$ (với $N_c$ là số mẫu lớp $c$, $N$ là tổng số mẫu).
2. $P(\mathbf{x} \mid y = c)$ (Likelihood, độ hợp lý): xác suất quan sát được vector $\mathbf{x}$ nếu mẫu thực sự thuộc lớp $c$.
3. $P(\mathbf{x})$ (Evidence, bằng chứng): $\sum_{k=1}^{C} P(\mathbf{x} \mid y = k) P(y = k)$. Đại lượng này không phụ thuộc vào lớp $c$ đang xét.
4. $P(y = c \mid \mathbf{x})$ (Posterior, xác suất hậu nghiệm): xác suất cần tìm.

Theo quy tắc Ước lượng hậu nghiệm cực đại (MAP), ta chọn lớp có xác suất hậu nghiệm lớn nhất. Vì mẫu số $P(\mathbf{x}) > 0$ giống nhau ở mọi lớp nên có thể bỏ đi:

$$\hat{y} = \arg\max_{c} \Big[ P(y = c) \cdot P(x_1, x_2, \dots, x_d \mid y = c) \Big]$$

Nếu mỗi đặc trưng nhị phân có 2 giá trị thì $d$ đặc trưng có tới $2^d$ tổ hợp, không đủ dữ liệu để đếm trực tiếp $P(x_1, \dots, x_d \mid y = c)$. Naive Bayes giải quyết bằng giả thiết độc lập có điều kiện: khi đã biết nhãn $y = c$, các đặc trưng $x_1, \dots, x_d$ được coi là độc lập với nhau. Nhờ đó xác suất đồng thời tách thành tích:

$$P(x_1, x_2, \dots, x_d \mid y = c) = \prod_{j=1}^{d} P(x_j \mid y = c)$$

Khi cài đặt trên máy, nhân nhiều xác suất nhỏ hơn 1 lại sẽ làm kết quả tiến sát về `0.0` và bị tràn số dưới (underflow). Vì hàm logarit $\ln$ đồng biến và biến phép nhân thành phép cộng, công thức dự đoán an toàn dùng trong code là:

$$\hat{y} = \arg\max_{c} \left[ \ln P(y = c) + \sum_{j=1}^{d} \ln P(x_j \mid y = c) \right]$$

## 2. Ba biến thể Naive Bayes theo bản chất của dữ liệu

Cả ba biến thể chỉ khác nhau ở công thức tính $\ln P(x_j \mid y = c)$.

### Gaussian Naive Bayes (dữ liệu số thực liên tục)

Áp dụng cho số đo thực như chiều dài/rộng đài và cánh hoa (`iris.csv`) hay chỉ số tế bào (`breast-cancer-wisconsin.data`). Ta giả sử đặc trưng $x_j$ trong lớp $c$ tuân theo phân phối chuẩn $\mathcal{N}(\mu_{cj}, \sigma_{cj}^2)$:

$$P(x_j \mid y = c) = \frac{1}{\sqrt{2\pi\sigma_{cj}^2}} \exp\left( -\frac{(x_j - \mu_{cj})^2}{2\sigma_{cj}^2} \right)$$

Lấy logarit hai vế để ra công thức dùng trực tiếp trong NumPy (không cần `scipy.stats.norm`):

$$\ln P(x_j \mid y = c) = -\frac{1}{2} \ln(2\pi\sigma_{cj}^2) - \frac{(x_j - \mu_{cj})^2}{2\sigma_{cj}^2}$$

Tham số học từ tập huấn luyện của lớp $c$ là trung bình mẫu $\mu_{cj} = \frac{1}{N_c}\sum_{i \in c} x_{ij}$ và phương sai mẫu $\sigma_{cj}^2 = \frac{1}{N_c}\sum_{i \in c} (x_{ij} - \mu_{cj})^2 + \epsilon$, cộng $\epsilon = 10^{-9}$ để tránh chia cho 0 nếu một cột trong lớp $c$ toàn giá trị giống nhau.

### Bernoulli Naive Bayes (dữ liệu nhị phân 0 và 1)

Áp dụng khi mỗi cột chỉ ghi nhận có (`1`) hay không (`0`), như 30 triệu chứng bệnh (`bernoulli_nb_symptoms.csv`), 22 cột `has_...` trong bài động đất Nepal, hoặc đánh dấu từ có mặt trong văn bản.

Xác suất cột $j$ nhận giá trị `1` trong lớp $c$ (có làm trơn Laplace $\alpha = 1.0$, mẫu số cộng $2\alpha$ vì chỉ có hai giá trị `0` và `1`):

$$p_{cj} = \frac{\text{số mẫu lớp } c \text{ có } x_j = 1 + \alpha}{N_c + 2\alpha}$$

Với một mẫu mới có $x_j \in \{0, 1\}$, nếu $x_j = 1$ ta nhân với $p_{cj}$, nếu $x_j = 0$ ta nhân với $(1 - p_{cj})$. Viết gộp cả hai trường hợp thành một biểu thức để không phải rẽ nhánh `if`:

$$P(x_j \mid y = c) = x_j \cdot p_{cj} + (1 - x_j)(1 - p_{cj})$$

Điểm khác quan trọng với Multinomial là Bernoulli phạt cả sự vắng mặt của dấu hiệu ($x_j = 0$ vẫn góp đại lượng $\ln(1 - p_{cj})$ vào tổng).

### Multinomial Naive Bayes cho văn bản và bảng phân loại

Khi văn bản được biểu diễn dạng túi từ (Bag-of-Words), $x_j \in \{0, 1, 2, \dots\}$ là số lần từ thứ $j$ trong từ điển $d$ từ xuất hiện ở văn bản đó (ví dụ bài Bắc Nam và Email Spam `ex6DataPrepared`). Trong đời sống, nếu trước giờ bạn chưa từng nhận email hợp lệ nào chứa từ "trúng thưởng", không thể kết luận xác suất gặp từ đó trong thư bình thường bằng 0% tuyệt đối; nếu để bằng `0`, cả tích xác suất sẽ bị kéo về `0` chỉ vì một từ lạ. Cộng làm trơn Laplace $\alpha = 1$ giống như thêm một phiếu giữ chỗ cho mọi từ chưa gặp để mô hình không đánh trượt oan cả bức thư. Xác suất xuất hiện của từ $j$ trong lớp $c$ với làm trơn Laplace $\alpha$:

$$p_{cj} = \frac{\sum_{i \in c} x_{ij} + \alpha}{\sum_{i \in c} \sum_{k=1}^{d} x_{ik} + \alpha \cdot d}$$

Lưu ý mẫu số là tổng số lượt từ xuất hiện trong toàn bộ lớp $c$ cộng $\alpha d$, không phải số lượng văn bản $N_c$. Khi dự đoán cho văn bản $\mathbf{x}$, từ thứ $j$ lặp $x_j$ lần được góp vào tổng log xác suất với hệ số $x_j$ (từ không xuất hiện có $x_j = 0$ nên tự triệt tiêu):

$$\text{Log-Điểm}(c) = \ln P(y = c) + \sum_{j=1}^{d} x_j \ln(p_{cj})$$

Với dữ liệu bảng nhiều lựa chọn như `multinomial_nb_orders.csv` (mỗi cột $i$ có $M_i$ giá trị chữ rời rạc như `city`, `device`), xác suất để cột $i$ nhận giá trị $v$ trong lớp $k$ là:

$$P(x_i = v \mid y = k) = \frac{\text{count}(x_i = v, y = k) + \alpha}{N_k + M_i \cdot \alpha}$$

Nếu dùng thư viện cho loại bảng này, không được dùng `LabelEncoder` gán số `0, 1, ..., 19` cho cột chữ vì `MultinomialNB` sẽ hiểu nhầm mã số đó là số lần lặp lại. Phải dùng One-Hot Encoding hoặc tính trực tiếp theo công thức phân số trên.

## 3. Ví dụ tính tay bài văn bản Bắc Nam

Tập huấn luyện gồm 4 câu với từ điển 9 từ $V = \{\text{Hà-Nội, phở, cháo-lòng, bún-chả, ô-mai, bánh-giò, Sài-gòn, hủ-tiếu, bánh-bò}\}$ ($d = 9$):
- D1 (`B`): `[2, 1, 1, 0, 0, 0, 0, 0, 0]` (tổng 4 từ)
- D2 (`B`): `[1, 1, 0, 1, 1, 0, 0, 0, 0]` (tổng 4 từ)
- D3 (`B`): `[0, 1, 0, 0, 1, 1, 0, 0, 0]` (tổng 3 từ)
- D4 (`N`): `[0, 1, 0, 0, 0, 0, 1, 1, 1]` (tổng 4 từ)

Ta có $P(B) = 3/4$, $P(N) = 1/4$. Với Multinomial NB ($\alpha = 1$), tổng số lượt từ ở lớp `B` là $4 + 4 + 3 = 11$, mẫu số lớp `B` là $11 + 9 = 20$; ở lớp `N` tổng số lượt từ là $4$, mẫu số là $4 + 9 = 13$.

Xét câu kiểm thử D5: "Hà-Nội Hà-Nội bún-chả hủ-tiếu" có vector `[2, 0, 0, 1, 0, 0, 0, 1, 0]`:
- Với lớp `B`: "Hà-Nội" xuất hiện $2 + 1 + 0 = 3$ lần $\to p = \frac{3 + 1}{20} = \frac{4}{20}$; "bún-chả" 1 lần $\to \frac{2}{20}$; "hủ-tiếu" 0 lần $\to \frac{1}{20}$. Điểm tỉ lệ với $\frac{3}{4} \cdot \left(\frac{4}{20}\right)^2 \cdot \frac{2}{20} \cdot \frac{1}{20} = 0.00015$.
- Với lớp `N`: "Hà-Nội" 0 lần $\to \frac{1}{13}$; "bún-chả" 0 lần $\to \frac{1}{13}$; "hủ-tiếu" 1 lần $\to \frac{2}{13}$. Điểm tỉ lệ với $\frac{1}{4} \cdot \left(\frac{1}{13}\right)^2 \cdot \frac{1}{13} \cdot \frac{2}{13} \approx 0.0000175$.

Vì $0.00015 > 0.0000175$ (hay lấy $\ln$ thì $-8.805 > -10.953$), D5 được xếp vào lớp `B`.

## 4. Các độ đo đánh giá phân loại nhị phân

Gọi `pos_label` là nhãn dương (ví dụ `1` hoặc `4`). Bốn số đếm cơ bản gồm `TP` (`y_true == pos` và `y_pred == pos`), `FP` (`y_true != pos` và `y_pred == pos`), `FN` (`y_true == pos` và `y_pred != pos`), và `TN` (`y_true != pos` và `y_pred != pos`). Ma trận nhầm lẫn chuẩn sắp theo thứ tự `[âm, dương]` là `[[TN, FP], [FN, TP]]`.

$$\text{Accuracy} = \frac{TP + TN}{N}, \qquad \text{Precision} = \frac{TP}{TP + FP}, \qquad \text{Recall} = \frac{TP}{TP + FN}$$

$$F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$

Nếu mẫu số bằng `0` (ví dụ mô hình không dự đoán ca dương nào nên `TP + FP = 0`), quy ước trả về `0.0`. Trong thực tế, hai chỉ số này phục vụ hai nỗi sợ khác nhau: lọc thư rác ưu tiên Precision vì thà để lọt vài thư quảng cáo vào hộp thư đến còn hơn nhét nhầm email báo đậu học bổng vào mục Spam; ngược lại, tầm soát ung thư ưu tiên Recall vì thà báo nhầm để xét nghiệm lại còn hơn bỏ sót bệnh nhân mắc bệnh thật.

## 5. Bám sát từng hàm trong bài tập thực hành

Bài tập [bai_tap_thuc_hanh.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay02_Tuan2_NaiveBayes/bai_tap_thuc_hanh.py) cài đặt lại 6 khối kiến thức trên bằng NumPy thuần.

Hàm `train_test_split_numpy(X, y, test_ratio=0.2, seed=42)` dùng `rng = np.random.default_rng(seed)` tạo hoán vị `idx = rng.permutation(len(X))`, lấy `n_test = int(round(len(X) * test_ratio))` phần tử đầu làm tập test và phần còn lại làm tập train.

Cặp `fit_gaussian_nb(X_train, y_train, eps=1e-9)` và `predict_gaussian_nb(X_test, model)` lưu `classes = np.unique(y_train)`, `priors`, `means` và `vars = np.var(X_c, axis=0) + eps` trong từ điển `model`. Khi dự đoán cho từng hàng `x` của `X_test`, tính `log_pdf` bằng công thức Gauss thuần NumPy ở Mục 2, cộng `np.log(priors[i])` rồi trả về nhãn gốc `classes[np.argmax(scores)]`. Bộ test kiểm tra trực tiếp trên [iris.csv](file:///d:/MachineLearning/Week2/iris.csv) (yêu cầu accuracy tối thiểu 90%) và một tập có cột phương sai bằng 0.

Cặp `fit_bernoulli_nb(X_train, y_train, alpha=1.0)` và `predict_bernoulli_nb(X_test, model)` học ma trận xác suất `feature_probs` theo công thức $\frac{\sum (X_c == 1) + \alpha}{N_c + 2\alpha}$ và dự đoán bằng `np.clip(x * p + (1 - x) * (1 - p), 1e-12, 1.0)` trước khi lấy `np.log`.

Cặp `fit_multinomial_text_nb(X_train, y_train, alpha=1.0)` và `predict_multinomial_text_nb(X_test, model)` học `word_probs` theo tổng lượt từ trong lớp cộng $\alpha d$, rồi dự đoán bằng `np.log(prior) + np.sum(x * np.log(p_c))`. Cả Bernoulli và Multinomial được test trên bài Bắc Nam `D1..D6` để chắc chắn D5 ra `'B'` và D6 ra `'N'`.

Hàm `categorical_laplace_prob(col_values_class_k, xi_val, num_categories_M, alpha=1.0)` thực hiện công thức $\frac{\text{count} + \alpha}{N_k + M \alpha}$ của bài toán bảng nhiều lựa chọn.

Hàm `binary_classification_metrics(y_true, y_pred, pos_label=1)` trả về từ điển `{"accuracy", "precision", "recall", "f1", "confusion_matrix"}` theo đúng quy ước `[[TN, FP], [FN, TP]]`.

Chạy kiểm tra tại PowerShell:

```powershell
d:\MachineLearning\FinalProject\work\.venv\Scripts\python.exe d:\MachineLearning\OnTapThucHanh\Ngay02_Tuan2_NaiveBayes\bai_tap_thuc_hanh.py
```

## 6. Các bẫy dễ mất điểm và câu hỏi tự kiểm tra

Năm lỗi hay gặp nhất gồm: quên cộng `eps` vào phương sai trong `fit_gaussian_nb` dẫn đến lỗi chia 0, trả về chỉ số `np.argmax(scores)` thay vì nhãn gốc `classes[idx]` (sai ngay trên Iris nhãn chữ hoặc Ung thư vú nhãn `[2, 4]`), nhầm mẫu số của Multinomial văn bản (`tổng từ + alpha * d`) với Bernoulli (`N_c + 2 * alpha`), quên `np.clip` trước `np.log`, và quên kiểm tra chia cho 0 trong `Precision`/`Recall`/`F1`.

Năm câu hỏi tự kiểm tra trước khi đối chiếu [dap_an_tham_khao.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay02_Tuan2_NaiveBayes/dap_an_tham_khao.py):
1. Vì sao Naive Bayes được xếp vào nhóm mô hình sinh (generative model) và tại sao bỏ được mẫu số $P(\mathbf{x})$ khi dự đoán?
2. Khi phân loại cùng một văn bản, Multinomial NB và Bernoulli NB xử lý những từ có tần suất bằng `2` và bằng `0` khác nhau như thế nào?
3. Vì sao Gaussian NB không cần chuẩn hóa thang đo (`StandardScaler`) như K-NN?
4. Trong bài toán chẩn đoán ung thư vú (`2` lành tính, `4` ác tính), giữa Precision và Recall của lớp `4` thì chỉ số nào phản ánh nguy cơ bỏ sót bệnh nhân ung thư?
5. Tại sao trên dữ liệu danh mục như `multinomial_nb_orders.csv`, dùng `LabelEncoder` cho `X` lại làm tụt mạnh độ chính xác của `MultinomialNB`?
