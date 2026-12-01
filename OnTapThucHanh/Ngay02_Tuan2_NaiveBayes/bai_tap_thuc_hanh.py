"""
NGÀY 2 (TUẦN 2 & 2B): BÀI TẬP THỰC HÀNH NAIVE BAYES TỪ ĐẦU (100% PURE NUMPY)
============================================================================
Quy định khi làm bài:
- CHỈ được dùng `numpy` và thư viện chuẩn Python (`csv`, `math`, ...).
- KHÔNG import `sklearn`, `scipy`, `pandas`, `torch` vào các hàm làm bài.

Chạy chấm điểm tự động:
  d:\\MachineLearning\\FinalProject\\work\\.venv\\Scripts\\python.exe d:\\MachineLearning\\OnTapThucHanh\\Ngay02_Tuan2_NaiveBayes\\bai_tap_thuc_hanh.py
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

from _test_utils import check_array, check_condition, check_dict_keys, check_equal, check_scalar, run_test_suite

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
# BÀI 1 (1.5 điểm): Tự chia Train / Test bằng NumPy (không dùng sklearn)
# ==============================================================================
def train_test_split_numpy(X: np.ndarray, y: np.ndarray, test_ratio: float = 0.2, seed: int = 42):
    """
    Xáo trộn ngẫu nhiên và tách thành (X_train, X_test, y_train, y_test).
    Gợi ý:
        1. rng = np.random.default_rng(seed)
        2. idx = rng.permutation(len(X))
        3. n_test = int(round(len(X) * test_ratio))
        4. test_idx = idx[:n_test], train_idx = idx[n_test:]
        5. Trả về X[train_idx], X[test_idx], y[train_idx], y[test_idx]
    """
    # TODO: Viết code của bạn dưới đây
    X_arr = np.asarray(X)
    y_arr = np.asarray(y)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X_arr))
    n_test = int(round(len(X_arr) * test_ratio))
    test_idx = idx[:n_test]
    train_idx = idx[n_test:]
    return X_arr[train_idx], X_arr[test_idx], y_arr[train_idx], y_arr[test_idx


# ==============================================================================
# BÀI 2 (2.5 điểm): Tự cài Gaussian Naive Bayes thuần NumPy (không dùng scipy)
# ==============================================================================
def fit_gaussian_nb(X_train: np.ndarray, y_train: np.ndarray, eps: float = 1e-9) -> dict:
    """
    Học tham số Gaussian NB cho từng lớp c trong `classes = np.unique(y_train)`:
    Trả về dict:
        {
            "classes": classes,           # shape (C,)
            "priors": priors,             # shape (C,) float64
            "means": means,               # shape (C, d) float64
            "vars": vars_,                # shape (C, d) float64 (= np.var + eps)
        }
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm fit_gaussian_nb")


def predict_gaussian_nb(X_test: np.ndarray, model: dict) -> np.ndarray:
    """
    Dự đoán nhãn cho từng hàng x trong X_test bằng công thức log-PDF Gauss thuần NumPy:
        log_pdf = -0.5 * np.log(2.0 * np.pi * var_c) - ((x - mean_c) ** 2) / (2.0 * var_c)
        score_c = np.log(prior_c) + np.sum(log_pdf)
    Trả về mảng nhãn có shape (M,) lấy từ `model["classes"][np.argmax(scores)]`.
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm predict_gaussian_nb")


# ==============================================================================
# BÀI 3 (2.0 điểm): Tự cài Bernoulli Naive Bayes (cột nhị phân 0/1)
# ==============================================================================
def fit_bernoulli_nb(X_train: np.ndarray, y_train: np.ndarray, alpha: float = 1.0) -> dict:
    """
    Học tham số Bernoulli NB cho dữ liệu nhị phân 0/1:
        - p_c = (np.sum(X_c == 1, axis=0) + alpha) / (len(X_c) + 2.0 * alpha)
    Trả về dict {"classes": classes, "priors": priors, "feature_probs": p_mat}.
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm fit_bernoulli_nb")


def predict_bernoulli_nb(X_test: np.ndarray, model: dict) -> np.ndarray:
    """
    Với mỗi mẫu x trong X_test và mỗi lớp c:
        prob = x * p_c + (1.0 - x) * (1.0 - p_c)
        score_c = np.log(prior_c) + np.sum(np.log(np.clip(prob, 1e-12, 1.0)))
    Trả về mảng nhãn shape (M,).
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm predict_bernoulli_nb")


# ==============================================================================
# BÀI 4 (1.5 điểm): Tự cài Multinomial NB cho văn bản đếm tần suất từ
# ==============================================================================
def fit_multinomial_text_nb(X_train: np.ndarray, y_train: np.ndarray, alpha: float = 1.0) -> dict:
    """
    X_train có shape (N, d) chứa số lần xuất hiện của d từ trong từ điển.
    Với mỗi lớp c:
        p_c = (np.sum(X_c, axis=0) + alpha) / (np.sum(X_c) + alpha * d)
    Trả về dict {"classes": classes, "priors": priors, "word_probs": p_mat}.
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm fit_multinomial_text_nb")


def predict_multinomial_text_nb(X_test: np.ndarray, model: dict) -> np.ndarray:
    """
    Với mỗi mẫu x trong X_test và mỗi lớp c:
        score_c = np.log(prior_c) + np.sum(x * np.log(np.clip(p_c, 1e-12, 1.0)))
    Trả về mảng nhãn shape (M,).
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm predict_multinomial_text_nb")


# ==============================================================================
# BÀI 5 (1.0 điểm): Xác suất Laplace cho bảng phân loại nhiều lựa chọn
# ==============================================================================
def categorical_laplace_prob(col_values_class_k, xi_val, num_categories_M: int, alpha: float = 1.0) -> float:
    """
    Tính P(x_i = xi_val | y = k) = (count + alpha) / (N_k + num_categories_M * alpha)
    Trong đó count là số phần tử trong `col_values_class_k` bằng `xi_val`.
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm categorical_laplace_prob")


# ==============================================================================
# BÀI 6 (1.5 điểm): Tự cài đặt các độ đo Phân loại nhị phân (Accuracy, P, R, F1, CM)
# ==============================================================================
def binary_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, pos_label=1) -> dict:
    """
    Tính và trả về dict:
        - "accuracy": float
        - "precision": float (xử lý chia 0 -> 0.0)
        - "recall": float (xử lý chia 0 -> 0.0)
        - "f1": float (xử lý chia 0 -> 0.0)
        - "confusion_matrix": mảng int shape (2, 2) dạng [[TN, FP], [FN, TP]]
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm binary_classification_metrics")


# ==============================================================================
# HỆ THỐNG TEST CASE TỰ ĐỘNG (THANG 10.0)
# ==============================================================================
def _load_iris():
    p = WORKSPACE_ROOT / "Week2" / "iris.csv"
    if p.exists():
        feats, labels = [], []
        with p.open("r", encoding="utf-8-sig") as f:
            reader = csv.reader(f)
            next(reader)
            for r in reader:
                if r:
                    feats.append([float(v) for v in r[:4]])
                    labels.append(r[4].strip())
        return np.array(feats, dtype=np.float64), np.array(labels)
    rng = np.random.default_rng(10)
    X = np.vstack([
        rng.normal(1.0, 0.3, (50, 4)),
        rng.normal(4.0, 0.3, (50, 4)),
        rng.normal(7.0, 0.3, (50, 4)),
    ])
    y = np.array(["Setosa"] * 50 + ["Versicolor"] * 50 + ["Virginica"] * 50)
    return X, y


def run_tests(module=None):
    if module is None:
        module = sys.modules[__name__]

    X_bn = np.array([
        [1, 1, 1, 0, 0, 0, 0, 0, 0],
        [1, 1, 0, 1, 1, 0, 0, 0, 0],
        [0, 1, 0, 0, 1, 1, 0, 0, 0],
        [0, 1, 0, 0, 0, 0, 1, 1, 1],
    ], dtype=np.float64)
    y_bn = np.array(["B", "B", "B", "N"])
    X_bn_te = np.array([
        [1, 0, 0, 1, 0, 0, 0, 1, 0],
        [0, 1, 0, 0, 0, 0, 0, 1, 1],
    ], dtype=np.float64)

    X_txt = np.array([
        [2, 1, 1, 0, 0, 0, 0, 0, 0],
        [1, 1, 0, 1, 1, 0, 0, 0, 0],
        [0, 1, 0, 0, 1, 1, 0, 0, 0],
        [0, 1, 0, 0, 0, 0, 1, 1, 1],
    ], dtype=np.float64)
    X_txt_te = np.array([
        [2, 0, 0, 1, 0, 0, 0, 1, 0],
        [0, 1, 0, 0, 0, 0, 0, 1, 1],
    ], dtype=np.float64)

    def test_split():
        fn = getattr(module, "train_test_split_numpy")
        assert_no_external_lib(fn)
        X0 = np.arange(100).reshape(50, 2)
        y0 = np.arange(50)
        Xtr, Xte, ytr, yte = fn(X0, y0, test_ratio=0.2, seed=42)
        check_equal(len(Xtr), 40, "Số lượng mẫu train")
        check_equal(len(Xte), 10, "Số lượng mẫu test")
        check_equal(np.sort(np.concatenate([ytr, yte])), y0, "Bảo toàn đủ nhãn sau chia")
        Xtr2, Xte2, _, _ = fn(X0, y0, test_ratio=0.2, seed=42)
        check_equal(Xtr, Xtr2, "Tính tái lập theo seed (X_train)")
        check_equal(Xte, Xte2, "Tính tái lập theo seed (X_test)")

    def test_fit_gauss():
        fn_fit = getattr(module, "fit_gaussian_nb")
        assert_no_external_lib(fn_fit)
        Xg = np.array([[0.0, 5.0], [2.0, 5.0], [10.0, 8.0], [12.0, 10.0]])
        yg = np.array(["A", "A", "B", "B"])
        m = fn_fit(Xg, yg, eps=1e-9)
        check_dict_keys(m, ["classes", "priors", "means", "vars"], "Keys của model Gaussian NB")
        check_equal(m["classes"], np.array(["A", "B"]), "classes")
        check_array(m["priors"], [0.5, 0.5], "priors")
        check_array(m["means"], [[1.0, 5.0], [11.0, 9.0]], "means")
        check_array(m["vars"], [[1.0 + 1e-9, 1e-9], [1.0 + 1e-9, 1.0 + 1e-9]], "vars (có + eps cho cột std=0)")

    def test_pred_gauss():
        fn_pred = getattr(module, "predict_gaussian_nb")
        assert_no_external_lib(fn_pred)
        model_ref = {
            "classes": np.array(["A", "B"]),
            "priors": np.array([0.5, 0.5]),
            "means": np.array([[1.0, 5.0], [11.0, 9.0]]),
            "vars": np.array([[1.0 + 1e-9, 1e-9], [1.0 + 1e-9, 1.0 + 1e-9]]),
        }
        pred = fn_pred(np.array([[0.8, 5.0], [10.5, 9.2]]), model_ref)
        check_equal(pred, np.array(["A", "B"]), "Dự đoán từ model Gaussian NB dựng sẵn")

    def test_fit_bernoulli():
        fn_fit = getattr(module, "fit_bernoulli_nb")
        assert_no_external_lib(fn_fit)
        m = fn_fit(X_bn, y_bn, alpha=1.0)
        check_dict_keys(m, ["classes", "priors", "feature_probs"], "Keys của model Bernoulli NB")
        check_equal(m["classes"], np.array(["B", "N"]), "classes Bắc-Nam")
        check_array(m["priors"], [0.75, 0.25], "priors Bắc-Nam")
        exp_p = np.array([
            np.array([3, 4, 2, 2, 3, 2, 1, 1, 1], dtype=np.float64) / 5.0,
            np.array([1, 2, 1, 1, 1, 1, 2, 2, 2], dtype=np.float64) / 3.0,
        ])
        check_array(m["feature_probs"], exp_p, "feature_probs Bernoulli (alpha=1.0)")

    def test_pred_bernoulli():
        fn_pred = getattr(module, "predict_bernoulli_nb")
        assert_no_external_lib(fn_pred)
        model_ref = {
            "classes": np.array(["B", "N"]),
            "priors": np.array([0.75, 0.25]),
            "feature_probs": np.array([
                np.array([3, 4, 2, 2, 3, 2, 1, 1, 1], dtype=np.float64) / 5.0,
                np.array([1, 2, 1, 1, 1, 1, 2, 2, 2], dtype=np.float64) / 3.0,
            ]),
        }
        pred = fn_pred(X_bn_te, model_ref)
        check_equal(pred, np.array(["B", "N"]), "Dự đoán Bắc-Nam D5, D6 (Bernoulli)")

    def test_fit_multinomial():
        fn_fit = getattr(module, "fit_multinomial_text_nb")
        assert_no_external_lib(fn_fit)
        m = fn_fit(X_txt, y_bn, alpha=1.0)
        check_dict_keys(m, ["classes", "priors", "word_probs"], "Keys của model Multinomial NB")
        check_equal(m["classes"], np.array(["B", "N"]), "classes Bắc-Nam")
        check_array(m["priors"], [0.75, 0.25], "priors Bắc-Nam")
        exp_wp = np.array([
            np.array([4, 4, 2, 2, 3, 2, 1, 1, 1], dtype=np.float64) / 20.0,
            np.array([1, 2, 1, 1, 1, 1, 2, 2, 2], dtype=np.float64) / 13.0,
        ])
        check_array(m["word_probs"], exp_wp, "word_probs Multinomial (alpha=1.0)")

    def test_pred_multinomial():
        fn_pred = getattr(module, "predict_multinomial_text_nb")
        assert_no_external_lib(fn_pred)
        model_ref = {
            "classes": np.array(["B", "N"]),
            "priors": np.array([0.75, 0.25]),
            "word_probs": np.array([
                np.array([4, 4, 2, 2, 3, 2, 1, 1, 1], dtype=np.float64) / 20.0,
                np.array([1, 2, 1, 1, 1, 1, 2, 2, 2], dtype=np.float64) / 13.0,
            ]),
        }
        pred = fn_pred(X_txt_te, model_ref)
        check_equal(pred, np.array(["B", "N"]), "Dự đoán Bắc-Nam D5, D6 (Multinomial)")

    def test_cat_laplace():
        fn = getattr(module, "categorical_laplace_prob")
        assert_no_external_lib(fn)
        col = np.array(["ios", "web", "ios", "ios", "android"])
        check_scalar(fn(col, "ios", 5, 1.0), 4.0 / 10.0, "Xác suất giá trị 'ios' (M=5, alpha=1)")
        check_scalar(fn(col, "windows", 5, 1.0), 1.0 / 10.0, "Xác suất giá trị chưa gặp 'windows'")

    def test_metrics():
        fn = getattr(module, "binary_classification_metrics")
        assert_no_external_lib(fn)
        yt = np.array([4, 2, 4, 4, 2, 2])
        yp = np.array([4, 4, 4, 2, 2, 2])
        met = fn(yt, yp, pos_label=4)
        check_dict_keys(met, ["accuracy", "precision", "recall", "f1", "confusion_matrix"], "Keys độ đo phân loại")
        check_scalar(met["accuracy"], 4.0 / 6.0, "accuracy (pos_label=4)")
        check_scalar(met["precision"], 2.0 / 3.0, "precision (pos_label=4)")
        check_scalar(met["recall"], 2.0 / 3.0, "recall (pos_label=4)")
        check_scalar(met["f1"], 2.0 / 3.0, "f1 (pos_label=4)")
        check_equal(met["confusion_matrix"], np.array([[2, 1], [1, 2]]), "confusion_matrix [[TN, FP], [FN, TP]]")
        met0 = fn(np.array([1, 1, 0]), np.array([0, 0, 0]), pos_label=1)
        check_scalar(met0["precision"], 0.0, "precision khi TP + FP = 0")
        check_scalar(met0["f1"], 0.0, "f1 khi precision + recall = 0")

    def test_iris_integration():
        fn_split = getattr(module, "train_test_split_numpy")
        fn_fit = getattr(module, "fit_gaussian_nb")
        fn_pred = getattr(module, "predict_gaussian_nb")
        assert_no_external_lib(fn_split)
        assert_no_external_lib(fn_fit)
        assert_no_external_lib(fn_pred)
        X_ir, y_ir = _load_iris()
        Xtr_i, Xte_i, ytr_i, yte_i = fn_split(X_ir, y_ir, 0.2, 42)
        m_ir = fn_fit(Xtr_i, ytr_i)
        yp_ir = fn_pred(Xte_i, m_ir)
        check_condition(
            np.asarray(yp_ir).shape == yte_i.shape,
            "Iris shape dự đoán",
            f"shape={np.asarray(yp_ir).shape}",
            f"shape={yte_i.shape}",
        )
        acc_ir = float(np.mean(yp_ir == yte_i))
        check_condition(
            acc_ir >= 0.90,
            "Iris Gaussian NB Test Accuracy",
            f"Accuracy = {acc_ir:.2%}",
            "Accuracy >= 90.00%",
        )
        return f"Iris Acc={acc_ir:.2%}"

    return run_test_suite(
        "CHẤM ĐIỂM NGÀY 2 — NAIVE BAYES 3 BIẾN THỂ (THANG 100)",
        [
            ("[Bài 1]  train_test_split_numpy", 10, test_split),
            ("[Bài 2a] fit_gaussian_nb", 10, test_fit_gauss),
            ("[Bài 2b] predict_gaussian_nb", 10, test_pred_gauss),
            ("[Bài 3a] fit_bernoulli_nb", 10, test_fit_bernoulli),
            ("[Bài 3b] predict_bernoulli_nb", 10, test_pred_bernoulli),
            ("[Bài 4a] fit_multinomial_text_nb", 10, test_fit_multinomial),
            ("[Bài 4b] predict_multinomial_text_nb", 10, test_pred_multinomial),
            ("[Bài 5]  categorical_laplace_prob", 10, test_cat_laplace),
            ("[Bài 6]  binary_classification_metrics", 10, test_metrics),
            ("[Bài 7]  Integration Gaussian NB Iris", 10, test_iris_integration),
        ],
    )


if __name__ == "__main__":
    s, tot = run_tests()
    sys.exit(0 if s == tot else 1)
