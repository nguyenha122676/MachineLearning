# Lộ trình ôn tập 8 ngày môn Học Máy (từ con số 0 đến thi giữa kì)

Bộ tài liệu này được thiết kế cho 8 ngày ôn tập liên tiếp (mỗi ngày 4 đến 5 tiếng), bám sát nội dung 8 tuần học trong workspace (`Week1` đến `week8`). Toàn bộ phần code thực hành chỉ dùng **NumPy thuần** và có bộ kiểm thử tự động kiểm tra cấm thư viện ngoài (`sklearn`, `pandas`, `scipy`, `torch`, `tensorflow`, `cv2`, `keras`, `statsmodels`, `lightgbm`, `xgboost`, `seaborn`, `matplotlib`) qua AST, tương đồng với môi trường thi thực tế.

Tài liệu bổ trợ đặt trong thư mục này hoặc thư mục artifact:
- Sổ tay tra cứu nhanh lệnh NumPy: [cam_nang_numpy_pandas_sklearn_hoc_may.md](file:///C:/Users/bronz/.gemini/antigravity/brain/1d0bec6d-a54e-4554-8659-ef83ce70d909/cam_nang_numpy_pandas_sklearn_hoc_may.md)
- Tài liệu đọc thêm phần Perceptron và MLP từ tuần 7 và 8: [HOC_PERCEPTRON_VA_MLP_TU_SO_0_WEEK7_WEEK8.md](file:///d:/MachineLearning/OnTapThucHanh/HOC_PERCEPTRON_VA_MLP_TU_SO_0_WEEK7_WEEK8.md)

## Quy trình học chuẩn cho mỗi ngày (4 đến 5 tiếng)

1. Giờ 1: Đọc file `LY_THUYET_VA_HUONG_DAN.md` trong thư mục của ngày đó, ghi ra giấy công thức chính và tự tính lại ví dụ tay 2 đến 4 điểm.
2. Giờ 2: Đọc mục ánh xạ hàm sang code để hiểu rõ đầu vào, đầu ra và hình dạng (shape) từng hàm trong `bai_tap_thuc_hanh.py`.
3. Giờ 3 đến 4: Mở `bai_tap_thuc_hanh.py`, xóa `raise NotImplementedError`, tự code lại từng hàm bằng NumPy thuần và chạy `chay_test.bat` đến khi đạt `100 / 100 điểm`.
4. Nửa tiếng cuối: Đối chiếu với `dap_an_tham_khao.py`, ghi lại các lỗi dễ nhầm như chiều ma trận, rò rỉ dữ liệu chuẩn hóa hay điều kiện dừng.

## Cách chạy file `.bat` chấm điểm thang 100

Mỗi thư mục ngày đều có file [chay_test.bat](file:///d:/MachineLearning/OnTapThucHanh/Ngay01_Tuan1_KNN_LinearRegression/chay_test.bat) để chạy test mà không cần gõ lại lệnh dài:
- Nháy đúp `chay_test.bat` trong thư mục của ngày đang học để chấm `bai_tap_thuc_hanh.py` theo thang `100 điểm`. Làm xong hàm nào được cộng điểm ngay hàm đó.
- Khi làm sai, màn hình tự in ba dòng giúp bạn debug nhanh: `Case` (trường hợp sai), `Program output` (giá trị hàm bạn trả về) và `Expected output` (kết quả đúng mong đợi). Những hàm còn `raise NotImplementedError` sẽ hiện `[CHƯA LÀM]`.
- Muốn chạy thử đáp án chuẩn để kiểm tra môi trường, mở PowerShell hoặc CMD trong thư mục ngày rồi gõ `.\chay_test.bat dap_an`.
- Muốn chấm tổng hợp cả 8 ngày cùng lúc (tổng `800 điểm`), nháy đúp [chay_test_tat_ca.bat](file:///d:/MachineLearning/OnTapThucHanh/chay_test_tat_ca.bat) hoặc gõ `.\OnTapThucHanh\chay_test_tat_ca.bat dap_an` để xem kết quả 8 đáp án chuẩn.

Lệnh PowerShell chạy trực tiếp nếu không dùng `.bat`:

```powershell
.\OnTapThucHanh\Ngay01_Tuan1_KNN_LinearRegression\chay_test.bat
d:\MachineLearning\FinalProject\work\.venv\Scripts\python.exe OnTapThucHanh\Ngay01_Tuan1_KNN_LinearRegression\bai_tap_thuc_hanh.py
```

## Bảng mục lục 8 ngày

| Ngày | Nội dung trọng tâm và dữ liệu | File lý thuyết | File bài tập | Đáp án tham khảo |
| :--- | :--- | :--- | :--- | :--- |
| Ngày 1 | Khoảng cách Euclid, tương quan Pearson, K-NN hồi quy và Hồi quy tuyến tính OLS/Pinv (`SAT_GPA.csv`, `real_estate.csv`) | [LY_THUYET_VA_HUONG_DAN.md](file:///d:/MachineLearning/OnTapThucHanh/Ngay01_Tuan1_KNN_LinearRegression/LY_THUYET_VA_HUONG_DAN.md) | [bai_tap_thuc_hanh.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay01_Tuan1_KNN_LinearRegression/bai_tap_thuc_hanh.py) | [dap_an_tham_khao.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay01_Tuan1_KNN_LinearRegression/dap_an_tham_khao.py) |
| Ngày 2 | Định lý Bayes, MAP, log-trick và Gaussian / Bernoulli / Multinomial Naive Bayes (`iris.csv`) | [LY_THUYET_VA_HUONG_DAN.md](file:///d:/MachineLearning/OnTapThucHanh/Ngay02_Tuan2_NaiveBayes/LY_THUYET_VA_HUONG_DAN.md) | [bai_tap_thuc_hanh.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay02_Tuan2_NaiveBayes/bai_tap_thuc_hanh.py) | [dap_an_tham_khao.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay02_Tuan2_NaiveBayes/dap_an_tham_khao.py) |
| Ngày 3 | Chuẩn hóa Z-score không leak, K-NN phân loại, Sigmoid, Binary Cross-Entropy và Logistic Regression GD (`Admission_Predict.csv`) | [LY_THUYET_VA_HUONG_DAN.md](file:///d:/MachineLearning/OnTapThucHanh/Ngay03_Tuan3_KNN_LogisticRegression/LY_THUYET_VA_HUONG_DAN.md) | [bai_tap_thuc_hanh.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay03_Tuan3_KNN_LogisticRegression/bai_tap_thuc_hanh.py) | [dap_an_tham_khao.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay03_Tuan3_KNN_LogisticRegression/dap_an_tham_khao.py) |
| Ngày 4 | Mã hóa nhãn, One-Hot, Softmax ổn định số học, Cross-Entropy đa lớp, GradCheck và Macro F1 (`iris.csv`, `glass.csv`) | [LY_THUYET_VA_HUONG_DAN.md](file:///d:/MachineLearning/OnTapThucHanh/Ngay04_Tuan4_Multiclass_Softmax/LY_THUYET_VA_HUONG_DAN.md) | [bai_tap_thuc_hanh.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay04_Tuan4_Multiclass_Softmax/bai_tap_thuc_hanh.py) | [dap_an_tham_khao.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay04_Tuan4_Multiclass_Softmax/dap_an_tham_khao.py) |
| Ngày 5 | Centering, ma trận hiệp phương sai, Eigh/SVD giảm chiều PCA, phương sai giải thích và tái tạo (`iris.csv`) | [LY_THUYET_VA_HUONG_DAN.md](file:///d:/MachineLearning/OnTapThucHanh/Ngay05_Tuan5_PCA/LY_THUYET_VA_HUONG_DAN.md) | [bai_tap_thuc_hanh.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay05_Tuan5_PCA/bai_tap_thuc_hanh.py) | [dap_an_tham_khao.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay05_Tuan5_PCA/dap_an_tham_khao.py) |
| Ngày 6 | Ma trận tán xạ nội lớp S_W, liên lớp S_B, tỉ số Fisher và LDA giảm chiều (`iris.csv`, so sánh PCA vs LDA) | [LY_THUYET_VA_HUONG_DAN.md](file:///d:/MachineLearning/OnTapThucHanh/Ngay06_Tuan6_LDA/LY_THUYET_VA_HUONG_DAN.md) | [bai_tap_thuc_hanh.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay06_Tuan6_LDA/bai_tap_thuc_hanh.py) | [dap_an_tham_khao.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay06_Tuan6_LDA/dap_an_tham_khao.py) |
| Ngày 7 | Quy ước nhãn +1/-1, PLA, chứng minh bước cộng y_i * x_i và thuật toán Pocket (`sonar.all-data.csv`) | [LY_THUYET_VA_HUONG_DAN.md](file:///d:/MachineLearning/OnTapThucHanh/Ngay07_Tuan7_Perceptron/LY_THUYET_VA_HUONG_DAN.md) | [bai_tap_thuc_hanh.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay07_Tuan7_Perceptron/bai_tap_thuc_hanh.py) | [dap_an_tham_khao.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay07_Tuan7_Perceptron/dap_an_tham_khao.py) |
| Ngày 8 | Mạng MLP 2 lớp quy ước cột (d0, N), ReLU, Softmax đa lớp, Backpropagation và GradCheck (`Spiral`, `iris.csv`) | [LY_THUYET_VA_HUONG_DAN.md](file:///d:/MachineLearning/OnTapThucHanh/Ngay08_Tuan8_ANN_MLP/LY_THUYET_VA_HUONG_DAN.md) | [bai_tap_thuc_hanh.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay08_Tuan8_ANN_MLP/bai_tap_thuc_hanh.py) | [dap_an_tham_khao.py](file:///d:/MachineLearning/OnTapThucHanh/Ngay08_Tuan8_ANN_MLP/dap_an_tham_khao.py) |

## Mẹo làm bài thi trên máy chỉ có NumPy

- Kiểm tra chiều mảng trước khi nhân: dùng `X.shape` in nhanh để xác nhận dữ liệu đang ở dạng `(N, d)` (ngày 1 đến 7) hay dạng cột `(d, N)` (ngày 8).
- Luôn truyền `keepdims=True` khi gọi `np.mean`, `np.std`, `np.sum`, `np.max` trên một trục cụ thể để phép trừ hay chia broadcast không bị sai trục âm thầm.
- Chuẩn hóa, tính giá trị trung bình, độ lệch chuẩn hay tìm ma trận chiếu PCA/LDA chỉ được phép khớp trên tập train rồi mới áp dụng lên tập test.
- Dùng ổn định số học ở mọi chỗ có `exp` và `log`: trừ `max` trước `np.exp`, cộng `eps = 1e-12` trong `np.log`, hoặc kẹp `np.clip(z, -500, 500)` với Sigmoid.
- Chia bài làm thành các hàm nhỏ có chữ ký rõ ràng giống 8 file bài tập để dễ viết thêm test kiểm tra nhanh (như test một mẫu 2 điểm hoặc GradCheck) trước khi nộp.
