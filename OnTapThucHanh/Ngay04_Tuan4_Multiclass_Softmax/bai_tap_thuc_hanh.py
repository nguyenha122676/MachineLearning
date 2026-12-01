"""
NGÀY 4 (TUẦN 4): BÀI TẬP THỰC HÀNH MULTICLASS SOFTMAX REGRESSION (100% PURE NUMPY)
===================================================================================
Quy định khi làm bài:
- CHỈ được dùng `numpy` và thư viện chuẩn Python (`csv`, `math`, ...).
- KHÔNG import `sklearn`, `scipy`, `pandas`, `torch` vào các hàm làm bài.

Chạy chấm điểm tự động:
  d:\\MachineLearning\\FinalProject\\work\\.venv\\Scripts\\python.exe d:\\MachineLearning\\OnTapThucHanh\\Ngay04_Tuan4_Multiclass_Softmax\\bai_tap_thuc_hanh.py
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
# BÀI 1 (1.5 điểm): Mã hóa nhãn tổng quát (0..C-1) & Ma trận One-Hot
# ==============================================================================
def encode_labels(y) -> tuple:
    """
    Chuyển mảng nhãn bất kỳ (chữ hoặc số nhảy cóc như [1,2,3,5,6,7]) thành chỉ số 0..C-1.
    Gợi ý: `classes, y_idx = np.unique(np.asarray(y).ravel(), return_inverse=True)`
    Trả về `(y_idx.astype(np.int64), classes)`.
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm encode_labels")


def one_hot_encode(y_idx: np.ndarray, num_classes: int) -> np.ndarray:
    """
    Nhận mảng chỉ số nguyên `y_idx` (shape (N,), giá trị 0..num_classes-1).
    Trả về ma trận One-Hot `Y` shape (N, num_classes), dtype float64.
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm one_hot_encode")


# ==============================================================================
# BÀI 2 (2.0 điểm): Hàm Softmax ổn định số học (hỗ trợ cả 1D và 2D)
# ==============================================================================
def softmax_stable(Z: np.ndarray) -> np.ndarray:
    """
    Tính Softmax ổn định bằng cách trừ đi max theo trục lớp:
        - Nếu Z.ndim == 1 (shape (C,)): trừ max theo axis=0
        - Nếu Z.ndim == 2 (shape (N, C)): trừ max theo axis=1, giữ keepdims=True
    Trả về mảng xác suất cùng shape với Z, dtype float64.
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm softmax_stable")


# ==============================================================================
# BÀI 3 (1.0 điểm): Hàm mất mát Categorical Cross-Entropy
# ==============================================================================
def categorical_cross_entropy(Y_onehot: np.ndarray, P: np.ndarray) -> float:
    """
    Tính: -np.sum(Y_onehot * np.log(np.clip(P, 1e-15, 1.0))) / len(Y_onehot)
    Trả về float.
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm categorical_cross_entropy")


# ==============================================================================
# BÀI 4 (2.0 điểm): Tính Loss và Gradient (W, b) cho Softmax Regression
# ==============================================================================
def softmax_loss_and_grad(X: np.ndarray, Y_onehot: np.ndarray, W: np.ndarray, b: np.ndarray, l2: float = 0.0):
    """
    Đầu vào: X (N, d), Y_onehot (N, C), W (d, C), b (C,)
    Tính:
        P = softmax_stable(X @ W + b)
        loss = categorical_cross_entropy(Y_onehot, P) + 0.5 * l2 * float(np.sum(W * W))
        diff = (P - Y_onehot) / len(X)
        dW = X.T @ diff + l2 * W
        db = np.sum(diff, axis=0)
    Trả về `(loss, dW, db)`.
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm softmax_loss_and_grad")


# ==============================================================================
# BÀI 5 (2.0 điểm): Huấn luyện Mini-Batch GD & Dự đoán nhãn gốc
# ==============================================================================
def fit_softmax_minibatch(
    X_train: np.ndarray,
    y_train: np.ndarray,
    lr: float = 0.1,
    epochs: int = 300,
    batch_size: int = 32,
    l2: float = 0.0,
    seed: int = 42,
):
    """
    1. Gọi `y_idx, classes = encode_labels(y_train)`, `C = len(classes)`, `Y = one_hot_encode(y_idx, C)`.
    2. Khởi tạo `W = np.zeros((d, C))`, `b = np.zeros(C)`.
    3. Dùng `rng = np.random.default_rng(seed)` xáo trộn mỗi epoch, chia mini-batch `batch_size`,
       gọi `softmax_loss_and_grad` và cập nhật `W -= lr * dW`, `b -= lr * db`.
    4. Lưu loss toàn tập cuối mỗi epoch vào `losses`.
    Trả về `(W, b, classes, losses)`.
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm fit_softmax_minibatch")


def predict_softmax(X: np.ndarray, W: np.ndarray, b: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """
    Tính `P = softmax_stable(X @ W + b)`, lấy `idx = np.argmax(P, axis=1)`,
    trả về nhãn gốc `classes[idx]` shape (N,).
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm predict_softmax")


# ==============================================================================
# BÀI 6 (1.5 điểm): Độ đo Đa lớp (Accuracy, Macro P/R/F1, Confusion Matrix)
# ==============================================================================
def multiclass_macro_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Tính độ đo đa lớp cho tập nhãn tổng hợp `classes = np.unique(np.concatenate([y_true, y_pred]))`:
    - Confusion matrix `cm` shape (C, C): `cm[i, j]` là số mẫu thật thuộc `classes[i]` bị đoán thành `classes[j]`.
    - Với mỗi lớp `c`:
        TP = cm[c, c]
        FP = sum(cm[:, c]) - TP
        FN = sum(cm[c, :]) - TP
        tính prec_c, rec_c, f1_c (mẫu số == 0 -> 0.0).
    Trả về dict:
        {"accuracy", "macro_precision", "macro_recall", "macro_f1", "confusion_matrix", "classes"}
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm multiclass_macro_metrics")


# ==============================================================================
# HỆ THỐNG TEST CASE TỰ ĐỘNG (THANG 10.0)
# ==============================================================================
def _load_iris():
    p = WORKSPACE_ROOT / "week4" / "iris.csv"
    if not p.exists():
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
    rng = np.random.default_rng(1)
    X = np.vstack([rng.normal(0, 0.3, (50, 4)), rng.normal(3, 0.3, (50, 4)), rng.normal(6, 0.3, (50, 4))])
    y = np.array(["Setosa"] * 50 + ["Versicolor"] * 50 + ["Virginica"] * 50)
    return X, y


def _load_glass():
    p = WORKSPACE_ROOT / "week4" / "glass.csv"
    if p.exists():
        feats, labels = [], []
        with p.open("r", encoding="utf-8-sig") as f:
            reader = csv.reader(f)
            for r in reader:
                if r:
                    feats.append([float(v) for v in r[:-1]])
                    labels.append(int(float(r[-1])))
        return np.array(feats, dtype=np.float64), np.array(labels, dtype=np.int64)
    rng = np.random.default_rng(2)
    X = rng.normal(0, 1, (180, 9))
    y = rng.choice([1, 2, 3, 5, 6, 7], size=180)
    return X, y


def run_tests(module=None):
    if module is None:
        module = sys.modules[__name__]

    def test_encode():
        fn_enc = getattr(module, "encode_labels")
        assert_no_external_lib(fn_enc)
        y_idx, classes = fn_enc(np.array([7, 1, 5, 1, 3, 2, 6]))
        check_equal(classes, [1, 2, 3, 5, 6, 7], "encode_labels trả về classes đã sắp xếp")
        check_equal(y_idx, [5, 0, 3, 0, 2, 1, 4], "encode_labels trả về chỉ số 0..C-1", check_dtype=np.int64)

    def test_one_hot():
        fn_oh = getattr(module, "one_hot_encode")
        assert_no_external_lib(fn_oh)
        Y_oh = fn_oh(np.array([2, 0, 1]), 3)
        check_array(
            Y_oh,
            [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            "one_hot_encode trên [2, 0, 1] với C=3",
            check_dtype=np.float64,
        )

    def test_softmax():
        fn = getattr(module, "softmax_stable")
        assert_no_external_lib(fn)
        e0 = np.exp(np.array([0.0, 1.0, -1.0]))
        p1_ref = e0 / np.sum(e0)
        p1 = fn(np.array([1e5, 1e5 + 1.0, 1e5 - 1.0]))
        check_array(p1, p1_ref, "softmax_stable 1D với logits 1e5", check_dtype=np.float64)
        e2 = np.exp(np.array([[0.0, 1.0], [0.0, 1.0]]))
        p2_ref = e2 / np.sum(e2, axis=1, keepdims=True)
        p2 = fn(np.array([[1000.0, 1001.0], [-1000.0, -999.0]]))
        check_array(p2, p2_ref, "softmax_stable 2D với logits +1000 và -1000", check_dtype=np.float64)

    def test_cce():
        fn = getattr(module, "categorical_cross_entropy")
        assert_no_external_lib(fn)
        Y = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        P = np.array([[1.0, 0.0, 0.0], [0.25, 0.5, 0.25]])
        loss = fn(Y, P)
        check_scalar(loss, -np.log(0.5) / 2.0, "Categorical Cross-Entropy trên 2 mẫu")

    def test_gradcheck():
        fn = getattr(module, "softmax_loss_and_grad")
        assert_no_external_lib(fn)
        rng = np.random.default_rng(7)
        Xn = rng.normal(0, 1, (8, 4))
        Yn = np.eye(3)[np.array([0, 1, 2, 0, 1, 2, 1, 0])]
        Wn = rng.normal(0, 0.2, (4, 3))
        bn = rng.normal(0, 0.2, (3,))
        _, dW, db = fn(Xn, Yn, Wn, bn, l2=0.05)

        eps = 1e-6
        num_dW = np.zeros_like(Wn)
        for r in range(Wn.shape[0]):
            for c in range(Wn.shape[1]):
                Wp = Wn.copy(); Wp[r, c] += eps
                Wm = Wn.copy(); Wm[r, c] -= eps
                num_dW[r, c] = (fn(Xn, Yn, Wp, bn, 0.05)[0] - fn(Xn, Yn, Wm, bn, 0.05)[0]) / (2 * eps)
        num_db = np.zeros_like(bn)
        for c in range(len(bn)):
            bp = bn.copy(); bp[c] += eps
            bm = bn.copy(); bm[c] -= eps
            num_db[c] = (fn(Xn, Yn, Wn, bp, 0.05)[0] - fn(Xn, Yn, Wn, bm, 0.05)[0]) / (2 * eps)

        check_array(
            dW,
            num_dW,
            "Numerical Gradient Check cho dW",
            rtol=1e-4,
            atol=1e-5,
            hint="Kiểm tra công thức dW = X.T @ ((P - Y) / N) + l2 * W.",
        )
        check_array(
            db,
            num_db,
            "Numerical Gradient Check cho db",
            rtol=1e-4,
            atol=1e-5,
            hint="Kiểm tra công thức db = np.sum((P - Y) / N, axis=0).",
        )

    def test_fit_minibatch():
        fn_fit = getattr(module, "fit_softmax_minibatch")
        assert_no_external_lib(fn_fit)
        X_ir, y_ir = _load_iris()
        mu, sd = X_ir.mean(axis=0), X_ir.std(axis=0)
        W, b, cls, losses = fn_fit((X_ir - mu) / sd, y_ir, lr=0.2, epochs=100, batch_size=32, l2=1e-4, seed=42)
        check_condition(W.shape == (4, 3), "Shape của W", f"shape={W.shape}", "shape=(4, 3)")
        check_condition(b.shape == (3,), "Shape của b", f"shape={b.shape}", "shape=(3,)")
        check_equal(cls, ["Setosa", "Versicolor", "Virginica"], "Thứ tự classes Iris")
        check_equal(len(losses), 100, "Số phần tử list losses")
        check_condition(
            losses[-1] < losses[0],
            "Loss giảm sau 100 epochs",
            f"losses[0]={losses[0]:.4f}, losses[-1]={losses[-1]:.4f}",
            "losses[-1] < losses[0]",
        )

    def test_predict_softmax():
        fn_pred = getattr(module, "predict_softmax")
        assert_no_external_lib(fn_pred)
        W = np.array([[2.0, -1.0, 0.0], [0.0, 2.0, -1.0]])
        b = np.array([0.0, 0.0, 3.0])
        cls = np.array(["A", "B", "C"])
        X = np.array([[3.0, 0.0], [0.0, 3.0], [0.0, 0.0]])
        yp = fn_pred(X, W, b, cls)
        check_equal(yp, np.array(["A", "B", "C"]), "predict_softmax từ W, b, classes dựng sẵn")

    def test_macro_metrics():
        fn = getattr(module, "multiclass_macro_metrics")
        assert_no_external_lib(fn)
        yt = np.array([1, 1, 2, 2, 5, 5])
        yp = np.array([1, 2, 2, 2, 5, 1])
        m = fn(yt, yp)
        check_dict_keys(
            m,
            ["accuracy", "macro_precision", "macro_recall", "macro_f1", "confusion_matrix", "classes"],
            "Keys của multiclass_macro_metrics",
        )
        check_scalar(m["accuracy"], 4.0 / 6.0, "accuracy")
        check_scalar(m["macro_precision"], (0.5 + 2.0 / 3.0 + 1.0) / 3.0, "macro_precision")
        check_scalar(m["macro_recall"], (0.5 + 1.0 + 0.5) / 3.0, "macro_recall")
        check_scalar(m["macro_f1"], (0.5 + 0.8 + 2.0 / 3.0) / 3.0, "macro_f1")
        check_equal(m["classes"], np.array([1, 2, 5]), "classes")
        check_equal(m["confusion_matrix"], np.array([[1, 1, 0], [0, 2, 0], [1, 0, 1]]), "confusion_matrix")

    def test_iris_glass_integration():
        fn_fit = getattr(module, "fit_softmax_minibatch")
        fn_pred = getattr(module, "predict_softmax")
        assert_no_external_lib(fn_fit)
        assert_no_external_lib(fn_pred)
        X_ir, y_ir = _load_iris()
        rng = np.random.default_rng(42)
        idx = rng.permutation(len(X_ir))
        Xtr, Xte = X_ir[idx[:120]], X_ir[idx[120:]]
        ytr, yte = y_ir[idx[:120]], y_ir[idx[120:]]
        mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0)
        W, b, cls, _ = fn_fit((Xtr - mu) / sd, ytr, lr=0.2, epochs=250, batch_size=32, l2=1e-4, seed=42)
        yp = fn_pred((Xte - mu) / sd, W, b, cls)
        acc_ir = float(np.mean(yp == yte))
        check_condition(
            acc_ir >= 0.90,
            "Iris Test Accuracy",
            f"Accuracy = {acc_ir:.2%}",
            "Accuracy >= 90.00%",
        )

        X_gl, y_gl = _load_glass()
        mu_g, sd_g = X_gl.mean(axis=0), np.where(X_gl.std(axis=0) == 0, 1.0, X_gl.std(axis=0))
        Wg, bg, clsg, _ = fn_fit((X_gl - mu_g) / sd_g, y_gl, lr=0.2, epochs=150, batch_size=32, seed=42)
        yp_g = fn_pred((X_gl - mu_g) / sd_g, Wg, bg, clsg)
        pred_set = set(np.unique(yp_g).tolist())
        check_condition(
            pred_set.issubset({1, 2, 3, 5, 6, 7}),
            "Nhãn dự đoán glass.csv khớp tập nhãn gốc [1,2,3,5,6,7]",
            f"nhãn trả về = {sorted(pred_set)}",
            "tập con của [1, 2, 3, 5, 6, 7]",
        )
        return f"Iris Acc={acc_ir:.2%}"

    return run_test_suite(
        "CHẤM ĐIỂM NGÀY 4 — MULTICLASS SOFTMAX REGRESSION (THANG 100)",
        [
            ("[Bài 1a] encode_labels", 10, test_encode),
            ("[Bài 1b] one_hot_encode", 10, test_one_hot),
            ("[Bài 2]  softmax_stable 1D/2D", 15, test_softmax),
            ("[Bài 3]  categorical_cross_entropy", 10, test_cce),
            ("[Bài 4]  softmax_loss_and_grad (GradCheck)", 15, test_gradcheck),
            ("[Bài 5a] fit_softmax_minibatch", 15, test_fit_minibatch),
            ("[Bài 5b] predict_softmax", 5, test_predict_softmax),
            ("[Bài 6]  multiclass_macro_metrics", 10, test_macro_metrics),
            ("[Bài 7]  Integration Iris & Glass", 10, test_iris_glass_integration),
        ],
    )


if __name__ == "__main__":
    s, tot = run_tests()
    sys.exit(0 if s == tot else 1)
