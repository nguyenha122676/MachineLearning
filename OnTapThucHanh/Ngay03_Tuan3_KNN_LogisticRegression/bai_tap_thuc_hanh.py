"""
NGÀY 3 (TUẦN 3): BÀI TẬP THỰC HÀNH K-NN PHÂN LOẠI & LOGISTIC REGRESSION (100% PURE NUMPY)
=========================================================================================
Quy định khi làm bài:
- CHỈ được dùng `numpy` và thư viện chuẩn Python (`csv`, `math`, ...).
- KHÔNG import `sklearn`, `scipy`, `pandas`, `torch` vào các hàm làm bài.

Chạy chấm điểm tự động:
  d:\\MachineLearning\\FinalProject\\work\\.venv\\Scripts\\python.exe d:\\MachineLearning\\OnTapThucHanh\\Ngay03_Tuan3_KNN_LogisticRegression\\bai_tap_thuc_hanh.py
"""

import ast
import csv
import inspect
import sys
import textwrap
from pathlib import Path

import numpy as np

PARENT_DIR = Path(__file__).resolve().parents[1]
if str(PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(PARENT_DIR))

from _test_utils import check_array, check_condition, check_equal, check_scalar, run_test_suite

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN_LIBS = {"sklearn", "scipy", "pandas", "torch", "tensorflow"}


def assert_no_external_lib(fn):
    """Kiểm tra bằng AST bảo đảm hàm chỉ dùng Python chuẩn và NumPy."""
    src = textwrap.dedent(inspect.getsource(fn))
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_LIBS:
                    raise AssertionError(f"Hàm {fn.__name__} không được import '{root}'!")
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root = node.module.split(".")[0]
                if root in FORBIDDEN_LIBS:
                    raise AssertionError(f"Hàm {fn.__name__} không được import từ '{root}'!")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_LIBS:
            raise AssertionError(f"Hàm {fn.__name__} không được tham chiếu '{node.id}'!")


# ==============================================================================
# BÀI 1 (1.5 điểm): K-NN cho Phân loại (Biểu quyết đa số)
# ==============================================================================
def knn_classify_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, k: int) -> np.ndarray:
    """
    Với mỗi mẫu x_q trong X_test:
        1. Tính khoảng cách Euclid tới toàn bộ X_train.
        2. Chọn chỉ số của k hàng xóm gần nhất: `nearest = np.argsort(dists)[:k]`.
        3. Lấy các nhãn `neighbor_labels = y_arr[nearest]`.
        4. Đếm tần suất bằng `vals, counts = np.unique(neighbor_labels, return_counts=True)`,
           chọn `vals[np.argmax(counts)]` (nếu hòa phiếu tự động lấy nhãn nhỏ hơn).
    Lưu ý: Hỗ trợ cả X_train 1D (N,) hoặc 2D (N, d). Trả về mảng 1D shape (M,).
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm knn_classify_predict")


# ==============================================================================
# BÀI 2 (1.5 điểm): Chuẩn hóa Z-score không rò rỉ dữ liệu (Train-only fit)
# ==============================================================================
def standardize_no_leak(X_train: np.ndarray, X_test: np.ndarray):
    """
    Tính `mean = np.mean(X_tr, axis=0)` và `std = np.std(X_tr, axis=0)` CHỈ trên X_train.
    Những cột có `std == 0` thay thành `1.0` (dùng `np.where(std == 0, 1.0, std)`).
    Chuẩn hóa cả X_train và X_test bằng (X - mean) / std.
    Trả về tuple: `(X_train_scaled, X_test_scaled, mean, std)`.
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm standardize_no_leak")


# ==============================================================================
# BÀI 3 (1.5 điểm): Hàm Sigmoid ổn định số học
# ==============================================================================
def sigmoid(z):
    """
    Tính 1.0 / (1.0 + np.exp(-z_clipped)), với `z_clipped = np.clip(z, -500.0, 500.0)`.
    Hỗ trợ scalar, 1D hoặc 2D ndarray.
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm sigmoid")


# ==============================================================================
# BÀI 4 (1.5 điểm): Hàm mất mát Binary Cross-Entropy (Log Loss)
# ==============================================================================
def binary_cross_entropy(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """
    Tính: -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    Trong đó `p = np.clip(y_prob, 1e-15, 1.0 - 1e-15)` để tránh log(0).
    Trả về float.
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm binary_cross_entropy")


# ==============================================================================
# BÀI 5 (2.5 điểm): Huấn luyện Binary Logistic Regression bằng Gradient Descent
# ==============================================================================
def fit_logistic_gd(X_train: np.ndarray, y_train: np.ndarray, lr: float = 0.1, epochs: int = 1000, l2: float = 0.0):
    """
    Huấn luyện mô hình p = sigmoid(X @ w + b) tối thiểu hóa Binary Cross-Entropy (+ 0.5 * l2 * ||w||^2):
        - Khởi tạo w = np.zeros(d, dtype=np.float64), b = 0.0
        - Mỗi epoch:
            p = sigmoid(X @ w + b)
            loss = binary_cross_entropy(y, p) + 0.5 * l2 * np.sum(w ** 2)
            diff = p - y
            dW = (X.T @ diff) / N + l2 * w
            db = float(np.mean(diff))
            w -= lr * dW
            b -= lr * db
    Trả về `(w, float(b), losses)` với `losses` là list độ dài `epochs`.
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm fit_logistic_gd")


# ==============================================================================
# BÀI 6 (1.5 điểm): Dự đoán nhãn 0/1 và xác suất từ w, b đã học
# ==============================================================================
def predict_logistic(X: np.ndarray, w: np.ndarray, b: float, threshold: float = 0.5):
    """
    Tính `probs = sigmoid(X_arr @ w_arr + b)` (shape (N,)).
    Nhãn dự đoán `y_pred = (probs >= threshold).astype(np.int64)`.
    Trả về `(y_pred, probs)`.
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm predict_logistic")


# ==============================================================================
# HỆ THỐNG TEST CASE TỰ ĐỘNG (THANG 10.0)
# ==============================================================================
def _load_admission():
    p = WORKSPACE_ROOT / "Week3" / "Admission_Predict.csv"
    if p.exists():
        rows = []
        with p.open("r", encoding="utf-8-sig") as f:
            reader = csv.reader(f)
            next(reader)
            for r in reader:
                if r:
                    rows.append([float(v) for v in r[1:]])  # bỏ Serial No.
        arr = np.array(rows, dtype=np.float64)
        X = arr[:, :-1]
        y = (arr[:, -1] >= 0.75).astype(np.int64)
        return X, y
    rng = np.random.default_rng(3)
    X = rng.normal(0, 1, (400, 7))
    z = 1.2 * X[:, 0] + 1.5 * X[:, 5] - 0.3
    y = (z >= 0).astype(np.int64)
    return X, y


def run_tests(module=None):
    if module is None:
        module = sys.modules[__name__]

    def test_knn_clf():
        fn = getattr(module, "knn_classify_predict")
        assert_no_external_lib(fn)
        X_tr = np.array([[0.0, 0.0], [0.2, 0.1], [0.1, 0.2], [5.0, 5.0], [5.1, 5.2], [5.2, 4.9]])
        y_tr = np.array([0, 0, 0, 1, 1, 1])
        yp = fn(X_tr, y_tr, np.array([[0.05, 0.05], [5.05, 5.05]]), k=3)
        check_equal(yp, [0, 1], "K-NN phân loại 2D (k=3)")
        hours = np.array([0.5, 1.0, 1.5, 4.0, 4.5, 5.0])
        lbls = np.array([0, 0, 0, 1, 1, 1])
        yp1 = fn(hours, lbls, np.array([1.2, 4.3]), k=3)
        check_equal(yp1, [0, 1], "K-NN phân loại 1D Giờ học - Đỗ/Trượt")

    def test_std_no_leak():
        fn = getattr(module, "standardize_no_leak")
        assert_no_external_lib(fn)
        Xtr = np.array([[1.0, 5.0], [3.0, 5.0]])
        Xte = np.array([[5.0, 9.0]])
        Xtr_s, Xte_s, mu, sd = fn(Xtr, Xte)
        check_array(mu, [2.0, 5.0], "mean học từ X_train")
        check_array(sd, [1.0, 1.0], "std (cột hằng số 5.0 phải thay bằng 1.0)")
        check_array(Xtr_s, [[-1.0, 0.0], [1.0, 0.0]], "X_train sau chuẩn hóa")
        check_array(Xte_s, [[3.0, 4.0]], "X_test sau chuẩn hóa bằng mean/std của train")

    def test_sigmoid():
        fn = getattr(module, "sigmoid")
        assert_no_external_lib(fn)
        check_scalar(fn(0.0), 0.5, "sigmoid(0.0)")
        arr = np.asarray(fn(np.array([-1000.0, 0.0, 1000.0])), dtype=np.float64)
        check_condition(
            arr.shape == (3,) and bool(np.all(np.isfinite(arr))),
            "sigmoid([-1000, 0, 1000]) hữu hạn không NaN/Inf",
            f"output = {arr}",
            "mảng 3 phần tử hữu hạn gần [0.0, 0.5, 1.0]",
            hint="Nhớ gọi np.clip(z, -500.0, 500.0) trước khi tính np.exp(-z).",
        )
        check_array(arr, [0.0, 0.5, 1.0], "Giá trị sigmoid tại [-1000, 0, 1000]", atol=1e-10)

    def test_bce():
        fn = getattr(module, "binary_cross_entropy")
        assert_no_external_lib(fn)
        loss_perfect = fn(np.array([1, 0]), np.array([1.0, 0.0]))
        check_scalar(loss_perfect, 0.0, "BCE khi dự đoán đúng tuyệt đối [1.0, 0.0]", tol=1e-10)
        loss_mid = fn(np.array([1, 0]), np.array([0.5, 0.5]))
        check_scalar(loss_mid, np.log(2.0), "BCE khi p=[0.5, 0.5]")

    def test_fit_gd():
        fn = getattr(module, "fit_logistic_gd")
        assert_no_external_lib(fn)
        X_h = np.array([
            0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 1.75, 2.00, 2.25, 2.50,
            2.75, 3.00, 3.25, 3.50, 4.00, 4.25, 4.50, 4.75, 5.00, 5.50
        ]).reshape(-1, 1)
        y_h = np.array([0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1])
        w, b, losses = fn(X_h, y_h, lr=0.2, epochs=1500, l2=0.0)
        check_condition(w.shape == (1,), "Shape của w", f"shape={w.shape}", "shape=(1,)")
        check_condition(isinstance(b, float), "Kiểu của b", f"type={type(b).__name__}", "float")
        check_equal(len(losses), 1500, "Độ dài list losses theo số epochs")
        check_condition(
            losses[-1] < losses[0],
            "Loss giảm sau khi huấn luyện",
            f"losses[0]={losses[0]:.4f}, losses[-1]={losses[-1]:.4f}",
            "losses[-1] < losses[0]",
        )
        check_condition(
            float(w[0]) > 0.5 and b < -1.0,
            "Dấu và độ lớn nghiệm w, b bài Giờ học",
            f"w[0]={float(w[0]):.4f}, b={b:.4f}",
            "w[0] > 0.5 và b < -1.0",
        )

    def test_pred_logistic():
        fn_p = getattr(module, "predict_logistic")
        assert_no_external_lib(fn_p)
        X_t = np.array([[0.0, 0.0], [2.0, 0.0], [-2.0, 0.0]])
        w_t = np.array([1.0, 0.0])
        yp, prob = fn_p(X_t, w_t, b=0.0, threshold=0.5)
        exp_prob = 1.0 / (1.0 + np.exp(-np.array([0.0, 2.0, -2.0])))
        check_array(prob, exp_prob, "Xác suất probs với w=[1, 0], b=0")
        check_equal(yp, np.array([1, 1, 0]), "Nhãn dự đoán ở ngưỡng threshold=0.5", check_dtype=np.int64)
        yp_hi, _ = fn_p(X_t, w_t, b=0.0, threshold=0.7)
        check_equal(yp_hi, np.array([0, 1, 0]), "Nhãn dự đoán ở ngưỡng threshold=0.7", check_dtype=np.int64)

    def test_admission_integration():
        fn_std = getattr(module, "standardize_no_leak")
        fn_fit = getattr(module, "fit_logistic_gd")
        fn_p = getattr(module, "predict_logistic")
        assert_no_external_lib(fn_std)
        assert_no_external_lib(fn_fit)
        assert_no_external_lib(fn_p)
        X_adm, y_adm = _load_admission()
        split = int(0.8 * len(X_adm))
        Xtr_a, Xte_a = X_adm[:split], X_adm[split:]
        ytr_a, yte_a = y_adm[:split], y_adm[split:]
        Xtr_s, Xte_s, _, _ = fn_std(Xtr_a, Xte_a)
        w_a, b_a, _ = fn_fit(Xtr_s, ytr_a, lr=0.2, epochs=800, l2=1e-3)
        yp_a, prob_a = fn_p(Xte_s, w_a, b_a)
        acc_a = float(np.mean(yp_a == yte_a))
        check_condition(
            acc_a >= 0.80,
            "Admission_Predict Test Accuracy",
            f"Accuracy = {acc_a:.2%}",
            "Accuracy >= 80.00%",
        )
        return f"Test Acc={acc_a:.2%}"

    return run_test_suite(
        "CHẤM ĐIỂM NGÀY 3 — K-NN & BINARY LOGISTIC REGRESSION (THANG 100)",
        [
            ("[Bài 1] knn_classify_predict", 15, test_knn_clf),
            ("[Bài 2] standardize_no_leak", 15, test_std_no_leak),
            ("[Bài 3] sigmoid ổn định số học", 15, test_sigmoid),
            ("[Bài 4] binary_cross_entropy", 15, test_bce),
            ("[Bài 5] fit_logistic_gd", 20, test_fit_gd),
            ("[Bài 6] predict_logistic", 10, test_pred_logistic),
            ("[Bài 7] Integration Admission_Predict", 10, test_admission_integration),
        ],
    )


if __name__ == "__main__":
    s, tot = run_tests()
    sys.exit(0 if s == tot else 1)
