"""
NGÀY 7 (TUẦN 7): BÀI TẬP THỰC HÀNH PERCEPTRON PLA & POCKET (100% PURE NUMPY)
=============================================================================
Quy định khi làm bài:
- CHỈ được dùng `numpy` và thư viện chuẩn Python (`csv`, `math`, ...).
- KHÔNG import `sklearn`, `scipy`, `pandas`, `torch` vào các hàm làm bài.

Chạy chấm điểm tự động:
  d:\\MachineLearning\\FinalProject\\work\\.venv\\Scripts\\python.exe d:\\MachineLearning\\OnTapThucHanh\\Ngay07_Tuan7_Perceptron\\bai_tap_thuc_hanh.py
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

from _test_utils import check_array, check_condition, check_equal, check_raises, run_test_suite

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
# BÀI 1 (1.0 điểm): Chuyển nhãn bất kỳ sang chuẩn Perceptron {-1, +1}
# ==============================================================================
def to_pm_one(y, pos_label) -> np.ndarray:
    """
    Trả về mảng int64 gồm +1 tại những phần tử bằng `pos_label`, và -1 ở phần còn lại.
    Ví dụ: to_pm_one(['M', 'R', 'M'], 'M') -> array([1, -1, 1], dtype=int64)
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm to_pm_one")


# ==============================================================================
# BÀI 2 (1.5 điểm): Dự đoán nhãn {-1, +1} từ (w, b), xử lý đúng trường hợp z == 0
# ==============================================================================
def perceptron_predict_raw(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    """
    Tính z = X @ w + b:
        - Nếu z >= 0.0 -> +1
        - Nếu z <  0.0 -> -1
    Trả về mảng int64 shape (N,). (KHÔNG để z == 0 trả về 0!)
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm perceptron_predict_raw")


# ==============================================================================
# BÀI 3 (1.0 điểm): Đếm số mẫu bị phân loại sai
# ==============================================================================
def count_misclassified(X: np.ndarray, y_pm: np.ndarray, w: np.ndarray, b: float) -> int:
    """
    Gọi `perceptron_predict_raw(X, w, b)` và trả về số nguyên (`int`) số mẫu đoán khác `y_pm`.
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm count_misclassified")


# ==============================================================================
# BÀI 4 (3.5 điểm): Thuật toán Perceptron PLA + Pocket Algorithm
# ==============================================================================
def fit_perceptron_pla(
    X_train: np.ndarray,
    y_pm: np.ndarray,
    eta: float = 1.0,
    max_epochs: int = 500,
    seed: int = 42,
):
    """
    Huấn luyện Perceptron với y_pm thuộc {-1, +1}:
        1. Khởi tạo w = np.zeros(d, dtype=np.float64), b = 0.0
        2. Lưu best_w, best_b, min_err = count_misclassified(...)
        3. Dùng `rng = np.random.default_rng(seed)`, mỗi epoch xáo trộn `rng.permutation(N)`:
           - Với mỗi mẫu i: nếu `perceptron_predict_raw(X[i:i+1], w, b)[0] != y_pm[i]`:
               w += eta * y_pm[i] * X[i]
               b += eta * y_pm[i]
               n_updates += 1
           - Sau mỗi epoch, kiểm tra `err = count_misclassified(X_train, y_pm, w, b)`:
               nếu err < min_err: cập nhật best_w, best_b, min_err
               nếu err == 0: trả về `(w, float(b), n_updates, True)` (hội tụ!)
        4. Hết max_epochs mà chưa hội tụ: trả về `(best_w, float(best_b), n_updates, False)`.
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm fit_perceptron_pla")


# ==============================================================================
# BÀI 5 (1.5 điểm): Tính tọa độ đường phân chia 2D x2 theo x1
# ==============================================================================
def decision_boundary_2d(w: np.ndarray, b: float, x1_vals: np.ndarray) -> np.ndarray:
    """
    Với w = [w0, w1]: đường thẳng là w0 * x1 + w1 * x2 + b = 0
    -> x2 = -(w0 * x1 + b) / w1.
    Nếu abs(w[1]) < 1e-12 thì raise ValueError("Đường thẳng đứng, w[1] gần 0!").
    Trả về mảng float64 cùng shape với x1_vals.
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm decision_boundary_2d")


# ==============================================================================
# HỆ THỐNG TEST CASE TỰ ĐỘNG (THANG 10.0)
# ==============================================================================
def _load_sonar():
    p = WORKSPACE_ROOT / "week7" / "sonar.all-data.csv"
    if p.exists():
        feats, labels = [], []
        with p.open("r", encoding="utf-8-sig") as f:
            reader = csv.reader(f)
            for r in reader:
                if r:
                    feats.append([float(v) for v in r[:-1]])
                    labels.append(r[-1].strip())
        return np.array(feats, dtype=np.float64), np.array(labels)
    rng = np.random.default_rng(7)
    X = np.vstack([rng.normal(0.5, 0.3, (100, 60)), rng.normal(-0.5, 0.3, (100, 60))])
    y = np.array(["M"] * 100 + ["R"] * 100)
    return X, y


def run_tests(module=None):
    if module is None:
        module = sys.modules[__name__]

    def test_to_pm_one():
        fn = getattr(module, "to_pm_one")
        assert_no_external_lib(fn)
        out = fn(["M", "R", "M", "R"], pos_label="M")
        check_equal(out, np.array([1, -1, 1, -1]), "Chuyển nhãn ['M', 'R', 'M', 'R']", check_dtype=np.int64)
        out2 = fn(np.array([0, 1, 0]), pos_label=1)
        check_equal(out2, np.array([-1, 1, -1]), "Chuyển nhãn [0, 1, 0]", check_dtype=np.int64)

    def test_predict_raw():
        fn = getattr(module, "perceptron_predict_raw")
        assert_no_external_lib(fn)
        X = np.array([[0.0, 0.0], [2.0, 1.0], [-2.0, 0.0]])
        w = np.array([1.0, 0.0])
        pred = fn(X, w, b=0.0)
        check_equal(
            pred,
            np.array([1, 1, -1]),
            "Dự đoán Perceptron (điểm z == 0 phải ra +1)",
            check_dtype=np.int64,
            hint="Dùng np.where(X @ w + b >= 0.0, 1, -1).astype(np.int64) thay vì np.sign.",
        )

    def test_count_err():
        fn = getattr(module, "count_misclassified")
        assert_no_external_lib(fn)
        X = np.array([[1.0, 1.0], [2.0, 2.0], [-1.0, -1.0], [0.5, 0.5]])
        y_pm = np.array([1, 1, -1, -1])
        err = fn(X, y_pm, np.array([1.0, 1.0]), 0.0)
        check_equal(err, 1, "Đếm số mẫu phân loại sai", check_dtype=int)

    def test_fit_pla():
        fn = getattr(module, "fit_perceptron_pla")
        assert_no_external_lib(fn)
        rng = np.random.default_rng(2)
        X0 = rng.multivariate_normal([2.0, 2.0], [[0.2, 0.0], [0.0, 0.2]], 30)
        X1 = rng.multivariate_normal([5.0, 5.0], [[0.2, 0.0], [0.0, 0.2]], 30)
        X_sep = np.vstack([X0, X1])
        y_sep = np.array([-1] * 30 + [1] * 30)
        w_s, b_s, n_upd, conv = fn(X_sep, y_sep, eta=1.0, max_epochs=200, seed=42)
        check_equal(conv, True, "Hội tụ trên dữ liệu tách tuyến tính (converged)")
        check_condition(n_upd > 0, "Số lần cập nhật > 0", f"n_updates={n_upd}", "n_updates > 0")
        err_sep = int(np.sum(np.where(X_sep @ w_s + b_s >= 0.0, 1, -1) != y_sep))
        check_equal(err_sep, 0, "Số điểm sai trên dữ liệu tách tuyến tính sau huấn luyện")

        X_xor = np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
        y_xor = np.array([-1, -1, 1, 1])
        w_x, _, _, conv_x = fn(X_xor, y_xor, eta=1.0, max_epochs=30, seed=42)
        check_equal(conv_x, False, "Không hội tụ trên XOR (converged=False)")
        check_condition(w_x.shape == (2,), "Shape của w trên XOR", f"shape={w_x.shape}", "shape=(2,)")

    def test_boundary():
        fn = getattr(module, "decision_boundary_2d")
        assert_no_external_lib(fn)
        x2 = fn(np.array([2.0, 4.0]), -8.0, np.array([0.0, 2.0, 4.0]))
        check_array(x2, [2.0, 1.0, 0.0], "Tọa độ x2 trên đường 2*x1 + 4*x2 - 8 = 0")
        check_raises(
            fn,
            (np.array([1.0, 0.0]), -2.0, np.array([0.0, 1.0])),
            {},
            ValueError,
            "Kiểm tra w[1] == 0 báo ValueError",
            hint="Kiểm tra if abs(float(w[1])) < 1e-12: raise ValueError.",
        )

    def test_sonar():
        fn_pm = getattr(module, "to_pm_one")
        fn_fit = getattr(module, "fit_perceptron_pla")
        fn_pred = getattr(module, "perceptron_predict_raw")
        assert_no_external_lib(fn_pm)
        assert_no_external_lib(fn_fit)
        assert_no_external_lib(fn_pred)
        X_so, y_so_raw = _load_sonar()
        y_so = fn_pm(y_so_raw, pos_label="M")
        rng = np.random.default_rng(42)
        idx = rng.permutation(len(X_so))
        sp = int(0.7 * len(X_so))
        Xtr, Xte = X_so[idx[:sp]], X_so[idx[sp:]]
        ytr, yte = y_so[idx[:sp]], y_so[idx[sp:]]
        mu = Xtr.mean(axis=0)
        sd = np.where(Xtr.std(axis=0) == 0, 1.0, Xtr.std(axis=0))
        w_so, b_so, _, _ = fn_fit((Xtr - mu) / sd, ytr, eta=0.1, max_epochs=300, seed=42)
        pred_so = fn_pred((Xte - mu) / sd, w_so, b_so)
        acc_so = float(np.mean(pred_so == yte))
        check_condition(
            acc_so >= 0.65,
            "Sonar Test Accuracy (Pocket PLA)",
            f"Accuracy = {acc_so:.2%}",
            "Accuracy >= 65.00%",
        )
        return f"Test Acc={acc_so:.2%}"

    return run_test_suite(
        "CHẤM ĐIỂM NGÀY 7 — PERCEPTRON PLA & POCKET (THANG 100)",
        [
            ("[Bài 1] to_pm_one", 15, test_to_pm_one),
            ("[Bài 2] perceptron_predict_raw", 15, test_predict_raw),
            ("[Bài 3] count_misclassified", 10, test_count_err),
            ("[Bài 4] fit_perceptron_pla & Pocket", 30, test_fit_pla),
            ("[Bài 5] decision_boundary_2d", 15, test_boundary),
            ("[Bài 6] Integration Sonar dataset", 15, test_sonar),
        ],
    )


if __name__ == "__main__":
    s, tot = run_tests()
    sys.exit(0 if s == tot else 1)
