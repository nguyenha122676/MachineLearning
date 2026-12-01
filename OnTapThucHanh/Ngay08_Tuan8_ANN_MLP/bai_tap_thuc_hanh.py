"""
NGÀY 8 (TUẦN 8): BÀI TẬP THỰC HÀNH MẠNG NƠ-RON ANN / MLP (100% PURE NUMPY)
===========================================================================
Quy định khi làm bài:
- CHỈ được dùng `numpy` và thư viện chuẩn Python (`csv`, `math`, ...).
- KHÔNG import `sklearn`, `scipy`, `pandas`, `torch` vào các hàm làm bài.
- Quy ước trong file này theo đúng notebook Tuần 8: mỗi CỘT là 1 mẫu -> X_col shape (d0, N).

Chạy chấm điểm tự động:
  d:\\MachineLearning\\FinalProject\\work\\.venv\\Scripts\\python.exe d:\\MachineLearning\\OnTapThucHanh\\Ngay08_Tuan8_ANN_MLP\\bai_tap_thuc_hanh.py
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

from _test_utils import check_array, check_condition, check_dict_keys, check_equal, run_test_suite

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
# BÀI 1 (1.5 điểm): Hàm ReLU xuôi & ngược (Forward & Backward)
# ==============================================================================
def relu(Z: np.ndarray) -> np.ndarray:
    """Trả về np.maximum(Z, 0.0) kiểu float64."""
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm relu")


def relu_backward(dA: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """
    Đạo hàm truyền ngược qua ReLU:
        dZ = copy(dA)
        dZ[Z <= 0] = 0.0
    (Lưu ý: không làm biến đổi mảng dA gốc truyền vào!)
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm relu_backward")


# ==============================================================================
# BÀI 2 (1.5 điểm): Khởi tạo tham số ANN 1 tầng ẩn (phá vỡ đối xứng)
# ==============================================================================
def init_ann_params(d0: int, d1: int, C: int, seed: int = 42) -> dict:
    """
    Dùng `rng = np.random.default_rng(seed)` khởi tạo dict:
        - "W1": 0.01 * rng.standard_normal((d0, d1))
        - "b1": np.zeros((d1, 1), dtype=np.float64)
        - "W2": 0.01 * rng.standard_normal((d1, C))
        - "b2": np.zeros((C, 1), dtype=np.float64)
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm init_ann_params")


# ==============================================================================
# BÀI 3 (2.0 điểm): Lan truyền xuôi (Forward Propagation) với quy ước cột (d0, N)
# ==============================================================================
def ann_forward(X_col: np.ndarray, params: dict):
    """
    Thực hiện:
        Z1 = W1.T @ X_col + b1                 # (d1, N)
        A1 = relu(Z1)                          # (d1, N)
        Z2 = W2.T @ A1 + b2                    # (C, N)
        Yhat = softmax ổn định theo axis=0     # (C, N)
    Trả về `(Yhat, {"Z1": Z1, "A1": A1, "Z2": Z2})`.
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm ann_forward")


# ==============================================================================
# BÀI 4 (2.5 điểm): Tính Loss Cross-Entropy (+ L2) và Lan truyền ngược (Backprop)
# ==============================================================================
def ann_loss_and_backward(X_col: np.ndarray, Y_onehot_col: np.ndarray, params: dict, cache: dict, l2: float = 0.0):
    """
    Với `Yhat` nhận từ ann_forward (hoặc tính lại từ cache["Z2"]) và `N = X_col.shape[1]`:
        - Cross-Entropy loss = -np.sum(Y_onehot_col * np.log(np.clip(Yhat, 1e-15, 1.0))) / N
        - L2 loss = 0.5 * l2 * (np.sum(W1 ** 2) + np.sum(W2 ** 2))
        - loss = ce_loss + l2_loss
        - E2 = (Yhat - Y_onehot_col) / N                 # (C, N)
        - dW2 = A1 @ E2.T + l2 * W2                      # (d1, C)
        - db2 = np.sum(E2, axis=1, keepdims=True)        # (C, 1)
        - E1_act = W2 @ E2                               # (d1, N)
        - E1 = relu_backward(E1_act, cache["Z1"])        # (d1, N)
        - dW1 = X_col @ E1.T + l2 * W1                   # (d0, d1)
        - db1 = np.sum(E1, axis=1, keepdims=True)        # (d1, 1)
    Trả về `(float(loss), {"dW1": dW1, "db1": db1, "dW2": dW2, "db2": db2})`.
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm ann_loss_and_backward")


# ==============================================================================
# BÀI 5 (2.5 điểm): Vòng lặp huấn luyện & Dự đoán ANN 3 tầng
# ==============================================================================
def fit_ann(
    X_col: np.ndarray,
    y_idx: np.ndarray,
    C: int,
    d1: int = 64,
    lr: float = 0.5,
    epochs: int = 1500,
    l2: float = 1e-4,
    seed: int = 42,
):
    """
    1. Tạo ma trận One-Hot cột `Y_oh` shape (C, N) từ `y_idx` (giá trị 0..C-1).
    2. Gọi `params = init_ann_params(X_col.shape[0], d1, C, seed=seed)`.
    3. Lặp `epochs` lần:
       - Forward: `_, cache = ann_forward(X_col, params)`
       - Backward: `loss, grads = ann_loss_and_backward(X_col, Y_oh, params, cache, l2=l2)`
       - Update: trừ `lr * grads[...]` cho W1, b1, W2, b2.
       - Ghi `loss` vào `losses`.
    Trả về `(params, losses)`.
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm fit_ann")


def predict_ann(X_col: np.ndarray, params: dict) -> np.ndarray:
    """
    Gọi `Yhat, _ = ann_forward(X_col, params)` và trả về `np.argmax(Yhat, axis=0)` (shape (N,)).
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm predict_ann")


# ==============================================================================
# HỆ THỐNG TEST CASE TỰ ĐỘNG (THANG 10.0)
# ==============================================================================
def _make_spiral_2d(n_per_class=80, C=3, seed=42):
    rng = np.random.default_rng(seed)
    X = np.zeros((2, n_per_class * C), dtype=np.float64)
    y = np.zeros(n_per_class * C, dtype=np.int64)
    for j in range(C):
        ix = slice(n_per_class * j, n_per_class * (j + 1))
        r = np.linspace(0.0, 1.0, n_per_class)
        t = np.linspace(j * 4.0, (j + 1) * 4.0, n_per_class) + rng.normal(0, 0.18, n_per_class)
        X[:, ix] = np.vstack([r * np.sin(t), r * np.cos(t)])
        y[ix] = j
    return X, y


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
        _, y_idx = np.unique(labels, return_inverse=True)
        return np.array(feats, dtype=np.float64), y_idx.astype(np.int64)
    rng = np.random.default_rng(8)
    X = np.vstack([rng.normal(0, 0.3, (50, 4)), rng.normal(3, 0.3, (50, 4)), rng.normal(6, 0.3, (50, 4))])
    y = np.array([0] * 50 + [1] * 50 + [2] * 50, dtype=np.int64)
    return X, y


def run_tests(module=None):
    if module is None:
        module = sys.modules[__name__]

    def _ref_forward(Xc, prm):
        Z1 = prm["W1"].T @ Xc + prm["b1"]
        A1 = np.maximum(Z1, 0.0)
        Z2 = prm["W2"].T @ A1 + prm["b2"]
        Z2s = Z2 - np.max(Z2, axis=0, keepdims=True)
        ez = np.exp(Z2s)
        Yhat = ez / np.sum(ez, axis=0, keepdims=True)
        return Yhat, {"Z1": Z1, "A1": A1, "Z2": Z2}

    def test_relu():
        fn_r = getattr(module, "relu")
        assert_no_external_lib(fn_r)
        Z = np.array([[-2.0, 0.0, 3.0], [1.0, -0.5, 4.0]])
        check_array(fn_r(Z), [[0.0, 0.0, 3.0], [1.0, 0.0, 4.0]], "relu trên ma trận 2x3", check_dtype=np.float64)

    def test_relu_backward():
        fn_rb = getattr(module, "relu_backward")
        assert_no_external_lib(fn_rb)
        Z = np.array([[-2.0, 0.0, 3.0], [1.0, -0.5, 4.0]])
        dA = np.ones_like(Z) * 5.0
        dA_orig = dA.copy()
        dZ = fn_rb(dA, Z)
        check_array(dZ, [[0.0, 0.0, 5.0], [5.0, 0.0, 5.0]], "relu_backward (Z <= 0 -> 0)")
        check_array(dA, dA_orig, "Không làm thay đổi mảng dA gốc truyền vào", hint="Dùng copy() trước khi gán dZ[Z <= 0] = 0.0.")

    def test_init():
        fn = getattr(module, "init_ann_params")
        assert_no_external_lib(fn)
        p = fn(4, 16, 3, seed=42)
        check_dict_keys(p, ["W1", "b1", "W2", "b2"], "Keys của init_ann_params")
        check_condition(p["W1"].shape == (4, 16), "Shape W1", f"shape={p['W1'].shape}", "shape=(4, 16)")
        check_condition(p["b1"].shape == (16, 1), "Shape b1", f"shape={p['b1'].shape}", "shape=(16, 1)")
        check_condition(p["W2"].shape == (16, 3), "Shape W2", f"shape={p['W2'].shape}", "shape=(16, 3)")
        check_condition(p["b2"].shape == (3, 1), "Shape b2", f"shape={p['b2'].shape}", "shape=(3, 1)")
        check_condition(
            bool(np.any(p["W1"] != 0.0) and np.any(p["W2"] != 0.0)),
            "Phá vỡ đối xứng W1, W2 khác 0",
            f"max|W1|={np.max(np.abs(p['W1'])):.4e}, max|W2|={np.max(np.abs(p['W2'])):.4e}",
            "khởi tạo ngẫu nhiên khác 0",
        )
        check_array(p["b1"], np.zeros((16, 1)), "b1 khởi tạo bằng 0")
        check_array(p["b2"], np.zeros((3, 1)), "b2 khởi tạo bằng 0")

    def test_forward():
        fn_fwd = getattr(module, "ann_forward")
        assert_no_external_lib(fn_fwd)
        p_fix = {
            "W1": np.array([[1.0, 1.0], [-1.0, 2.0]]),
            "b1": np.zeros((2, 1)),
            "W2": np.array([[1.0, 0.0], [0.0, 1.0]]),
            "b2": np.zeros((2, 1)),
        }
        Xc = np.array([[1.0, 0.0], [-1.0, 1.0]])
        Yhat, cache = fn_fwd(Xc, p_fix)
        exp_yhat, exp_cache = _ref_forward(Xc, p_fix)
        check_dict_keys(cache, ["Z1", "A1", "Z2"], "Keys trong cache của ann_forward")
        check_array(cache["Z1"], exp_cache["Z1"], "cache['Z1'] = W1.T @ X + b1")
        check_array(cache["A1"], exp_cache["A1"], "cache['A1'] = relu(Z1)")
        check_array(cache["Z2"], exp_cache["Z2"], "cache['Z2'] = W2.T @ A1 + b2")
        check_array(Yhat, exp_yhat, "Xác suất Softmax Yhat theo cột (axis=0)")

    def test_backward():
        fn_bwd = getattr(module, "ann_loss_and_backward")
        assert_no_external_lib(fn_bwd)
        rng = np.random.default_rng(11)
        Xc = rng.normal(0, 1, (3, 5))
        Yc = np.eye(3)[:, [0, 1, 2, 1, 0]]
        prm = {
            "W1": rng.normal(0, 0.3, (3, 4)),
            "b1": rng.normal(0, 0.2, (4, 1)),
            "W2": rng.normal(0, 0.3, (4, 3)),
            "b2": rng.normal(0, 0.2, (3, 1)),
        }
        _, cache = _ref_forward(Xc, prm)
        _, grads = fn_bwd(Xc, Yc, prm, cache, l2=0.05)
        check_dict_keys(grads, ["dW1", "db1", "dW2", "db2"], "Keys của grads")

        eps = 1e-6
        for k_p, k_g in [("W1", "dW1"), ("b1", "db1"), ("W2", "dW2"), ("b2", "db2")]:
            mat = prm[k_p]
            num_g = np.zeros_like(mat)
            for idx in np.ndindex(*mat.shape):
                orig = mat[idx]
                mat[idx] = orig + eps
                _, c_p = _ref_forward(Xc, prm)
                lp, _ = fn_bwd(Xc, Yc, prm, c_p, l2=0.05)
                mat[idx] = orig - eps
                _, c_m = _ref_forward(Xc, prm)
                lm, _ = fn_bwd(Xc, Yc, prm, c_m, l2=0.05)
                mat[idx] = orig
                num_g[idx] = (lp - lm) / (2.0 * eps)
            check_array(
                grads[k_g],
                num_g,
                f"Numerical GradCheck cho {k_g}",
                rtol=1e-4,
                atol=1e-5,
                hint="Kiểm tra axis, keepdims=True ở db1/db2, chia N ở E2 và +l2*W.",
            )

    def test_predict():
        fn_pred = getattr(module, "predict_ann")
        assert_no_external_lib(fn_pred)
        prm = {
            "W1": np.eye(3),
            "b1": np.zeros((3, 1)),
            "W2": np.eye(3),
            "b2": np.zeros((3, 1)),
        }
        Xc = np.array([[5.0, 0.0, 1.0], [1.0, 1.0, 4.0], [0.0, 6.0, 0.0]])
        pred = fn_pred(Xc, prm)
        check_equal(
            pred,
            np.array([0, 2, 1]),
            "predict_ann với tham số cố định",
            hint="predict_ann gọi ann_forward rồi lấy np.argmax(Yhat, axis=0).",
        )

    def test_fit():
        fn_fit = getattr(module, "fit_ann")
        assert_no_external_lib(fn_fit)
        rng = np.random.default_rng(1)
        Xc = np.hstack([rng.normal(-1.5, 0.3, (2, 15)), rng.normal(1.5, 0.3, (2, 15))])
        y_idx = np.array([0] * 15 + [1] * 15, dtype=np.int64)
        prm, losses = fn_fit(Xc, y_idx, C=2, d1=8, lr=0.2, epochs=200, l2=1e-4, seed=42)
        check_dict_keys(prm, ["W1", "b1", "W2", "b2"], "Keys của params sau fit_ann")
        check_equal(len(losses), 200, "Độ dài list losses")
        check_condition(
            losses[-1] < losses[0],
            "Loss giảm sau 200 epochs trên bài 2 lớp",
            f"losses[0]={losses[0]:.4f}, losses[-1]={losses[-1]:.4f}",
            "losses[-1] < losses[0]",
        )

    def test_integration():
        fn_fit = getattr(module, "fit_ann")
        fn_pred = getattr(module, "predict_ann")
        assert_no_external_lib(fn_fit)
        assert_no_external_lib(fn_pred)

        Xs, ys = _make_spiral_2d(n_per_class=60, C=3, seed=42)
        prm_s, losses_s = fn_fit(Xs, ys, C=3, d1=64, lr=1.0, epochs=1500, l2=1e-4, seed=42)
        pred_s = fn_pred(Xs, prm_s)
        acc_s = float(np.mean(pred_s == ys))
        check_condition(
            losses_s[-1] < losses_s[0] and acc_s >= 0.90,
            "Spiral 2D Accuracy",
            f"Accuracy = {acc_s:.2%}, loss: {losses_s[0]:.3f} -> {losses_s[-1]:.3f}",
            "Accuracy >= 90.00% và loss giảm",
        )

        Xi, yi = _load_iris()
        rng = np.random.default_rng(42)
        idx = rng.permutation(len(Xi))
        Xtr, Xte = Xi[idx[:120]], Xi[idx[120:]]
        ytr, yte = yi[idx[:120]], yi[idx[120:]]
        mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0)
        Xtr_c = ((Xtr - mu) / sd).T
        Xte_c = ((Xte - mu) / sd).T
        prm_i, _ = fn_fit(Xtr_c, ytr, C=3, d1=32, lr=0.2, epochs=800, l2=1e-4, seed=42)
        acc_i = float(np.mean(fn_pred(Xte_c, prm_i) == yte))
        check_condition(
            acc_i >= 0.90,
            "Iris Test Accuracy",
            f"Accuracy = {acc_i:.2%}",
            "Accuracy >= 90.00%",
        )
        return f"Spiral={acc_s:.1%}, Iris={acc_i:.1%}"

    return run_test_suite(
        "CHẤM ĐIỂM NGÀY 8 — MẠNG NƠ-RON ANN / MLP (THANG 100)",
        [
            ("[Bài 1a] relu", 10, test_relu),
            ("[Bài 1b] relu_backward", 10, test_relu_backward),
            ("[Bài 2]  init_ann_params", 10, test_init),
            ("[Bài 3]  ann_forward", 15, test_forward),
            ("[Bài 4]  ann_loss_and_backward (GradCheck)", 20, test_backward),
            ("[Bài 5a] predict_ann", 10, test_predict),
            ("[Bài 5b] fit_ann", 15, test_fit),
            ("[Bài 6]  Integration Spiral & Iris", 10, test_integration),
        ],
    )


if __name__ == "__main__":
    s, tot = run_tests()
    sys.exit(0 if s == tot else 1)
