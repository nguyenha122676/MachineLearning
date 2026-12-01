"""
NGÀY 5 (TUẦN 5): BÀI TẬP THỰC HÀNH GIẢM CHIỀU PCA (100% PURE NUMPY)
====================================================================
Quy định khi làm bài:
- CHỈ được dùng `numpy` và thư viện chuẩn Python (`csv`, `math`, ...).
- KHÔNG import `sklearn`, `scipy`, `pandas`, `torch` vào các hàm làm bài.

Chạy chấm điểm tự động:
  d:\\MachineLearning\\FinalProject\\work\\.venv\\Scripts\\python.exe d:\\MachineLearning\\OnTapThucHanh\\Ngay05_Tuan5_PCA\\bai_tap_thuc_hanh.py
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
# BÀI 1 (1.5 điểm): Dịch tâm (Center) và Chuẩn hóa (Scale) không rò rỉ dữ liệu
# ==============================================================================
def center_and_scale(X_train: np.ndarray, X_test: np.ndarray, scale: bool = True):
    """
    Tính `mean` (và `std` nếu `scale=True`) CHỈ trên X_train:
        - Nếu `scale=True`: std = np.where(raw_std == 0, 1.0, raw_std)
        - Nếu `scale=False`: std = np.ones(X_train.shape[1], dtype=np.float64)
    Biến đổi X_tr_out = (X_train - mean) / std và X_te_out = (X_test - mean) / std.
    Trả về `(X_tr_out, X_te_out, mean, std)`.
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm center_and_scale")


# ==============================================================================
# BÀI 2 (2.5 điểm): Cài đặt PCA bằng Ma trận hiệp phương sai + eigh
# ==============================================================================
def pca_fit_eigh(X_train: np.ndarray, n_components=None) -> dict:
    """
    Các bước:
        1. mean = np.mean(X_tr, axis=0), X_c = X_tr - mean
        2. C = (X_c.T @ X_c) / (len(X_tr) - 1)
        3. eigvals, eigvecs = np.linalg.eigh(C)
        4. Đảo ngược để sắp giảm dần: eigvals = eigvals[::-1], eigvecs = eigvecs[:, ::-1]
           (chặn âm nhỏ do sai số máy: eigvals = np.maximum(eigvals, 0.0))
        5. evr = eigvals / np.sum(eigvals)
        6. Chọn k = d nếu n_components is None else n_components
        7. Trả về dict:
           {
               "mean": mean,                               # shape (d,)
               "components": eigvecs[:, :k].T,             # shape (k, d)
               "eigenvalues": eigvals[:k],                 # shape (k,)
               "explained_variance_ratio": evr[:k],        # shape (k,)
           }
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm pca_fit_eigh")


# ==============================================================================
# BÀI 3 (2.0 điểm): Cài đặt PCA bằng SVD (ổn định số học hơn)
# ==============================================================================
def pca_fit_svd(X_train: np.ndarray, n_components=None) -> dict:
    """
    Các bước:
        1. mean = np.mean(X_tr, axis=0), X_c = X_tr - mean
        2. U, S, Vt = np.linalg.svd(X_c, full_matrices=False)
        3. all_eigvals = (S ** 2) / (len(X_tr) - 1)
        4. evr = all_eigvals / np.sum(all_eigvals)
        5. Chọn k = len(S) nếu n_components is None else n_components
        6. Trả về dict cùng định dạng bài 2:
           {"mean": mean, "components": Vt[:k], "eigenvalues": all_eigvals[:k], "explained_variance_ratio": evr[:k]}
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm pca_fit_svd")


# ==============================================================================
# BÀI 4 (2.0 điểm): Chiếu giảm chiều (transform) & Khôi phục (inverse_transform)
# ==============================================================================
def pca_transform(X: np.ndarray, pca_model: dict) -> np.ndarray:
    """
    Chiếu dữ liệu X (shape (M, d)) xuống không gian k chiều:
        Z = (X - pca_model["mean"]) @ pca_model["components"].T
    Trả về Z shape (M, k).
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm pca_transform")


def pca_inverse_transform(Z: np.ndarray, pca_model: dict) -> np.ndarray:
    """
    Khôi phục gần đúng dữ liệu từ Z (shape (M, k)) về không gian d chiều gốc:
        X_hat = Z @ pca_model["components"] + pca_model["mean"]
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm pca_inverse_transform")


# ==============================================================================
# BÀI 5 (2.0 điểm): Chọn số chiều k tối thiểu đạt ngưỡng phương sai tích lũy
# ==============================================================================
def select_n_components(explained_variance_ratio: np.ndarray, target_variance: float = 0.80) -> int:
    """
    Tính tổng phương sai tích lũy `cum = np.cumsum(explained_variance_ratio)`.
    Tìm số nguyên k nhỏ nhất (>= 1) sao cho `cum[k - 1] >= target_variance`.
    Gợi ý: `hits = np.flatnonzero(cum >= target_variance)` -> trả về `int(hits[0] + 1)`
    (nếu không đạt ngưỡng thì trả về `len(explained_variance_ratio)`).
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm select_n_components")


# ==============================================================================
# HỆ THỐNG TEST CASE TỰ ĐỘNG (THANG 10.0)
# ==============================================================================
def _load_iris():
    p = WORKSPACE_ROOT / "week5" / "iris.csv"
    if not p.exists():
        p = WORKSPACE_ROOT / "Week2" / "iris.csv"
    if p.exists():
        feats = []
        with p.open("r", encoding="utf-8-sig") as f:
            reader = csv.reader(f)
            next(reader)
            for r in reader:
                if r:
                    feats.append([float(v) for v in r[:4]])
        return np.array(feats, dtype=np.float64)
    rng = np.random.default_rng(5)
    z = rng.normal(0, 1, (150, 2))
    return np.hstack([z, 2.0 * z[:, :1] + rng.normal(0, 0.1, (150, 1)), -z[:, 1:] + rng.normal(0, 0.1, (150, 1))])


def run_tests(module=None):
    if module is None:
        module = sys.modules[__name__]

    def _ref_eigvals(X_data):
        Xc = X_data - np.mean(X_data, axis=0)
        cov = (Xc.T @ Xc) / float(len(X_data) - 1)
        ev, _ = np.linalg.eigh(cov)
        ev = np.maximum(ev[::-1], 0.0)
        evr = ev / np.sum(ev)
        return ev, evr

    def test_center_scale():
        fn = getattr(module, "center_and_scale")
        assert_no_external_lib(fn)
        Xtr = np.array([[2.0, 10.0], [4.0, 10.0]])
        Xte = np.array([[6.0, 14.0]])
        tr_s, te_s, mu, sd = fn(Xtr, Xte, scale=True)
        check_array(mu, [3.0, 10.0], "mean học từ X_train")
        check_array(sd, [1.0, 1.0], "std (cột hằng số 10.0 phải thay thành 1.0)")
        check_array(tr_s, [[-1.0, 0.0], [1.0, 0.0]], "X_train sau scale=True")
        check_array(te_s, [[3.0, 4.0]], "X_test sau scale=True")
        tr_c, te_c, _, sd_c = fn(Xtr, Xte, scale=False)
        check_array(sd_c, [1.0, 1.0], "std khi scale=False phải toàn 1.0")
        check_array(tr_c, [[-1.0, 0.0], [1.0, 0.0]], "X_train khi scale=False")
        check_array(te_c, [[3.0, 4.0]], "X_test khi scale=False")

    def test_pca_eigh():
        fn = getattr(module, "pca_fit_eigh")
        assert_no_external_lib(fn)
        X_ir = _load_iris()
        m_e = fn(X_ir, n_components=2)
        check_dict_keys(
            m_e,
            ["mean", "components", "eigenvalues", "explained_variance_ratio"],
            "Keys trả về của pca_fit_eigh",
        )
        W = m_e["components"]
        check_condition(W.shape == (2, 4), "Shape của components", f"shape={W.shape}", "shape=(2, 4)")
        check_array(W @ W.T, np.eye(2), "Tính trực chuẩn W @ W.T == I_2", atol=1e-6)
        ev_ref, evr_ref = _ref_eigvals(X_ir)
        check_array(m_e["eigenvalues"], ev_ref[:2], "2 trị riêng lớn nhất trên Iris")
        check_array(m_e["explained_variance_ratio"], evr_ref[:2], "EVR của 2 thành phần đầu trên Iris")
        return f"EVR 2D={float(np.sum(m_e['explained_variance_ratio'])):.4f}"

    def test_pca_svd():
        fn_svd = getattr(module, "pca_fit_svd")
        assert_no_external_lib(fn_svd)
        X_ir = _load_iris()
        m_s = fn_svd(X_ir, n_components=None)
        check_dict_keys(
            m_s,
            ["mean", "components", "eigenvalues", "explained_variance_ratio"],
            "Keys trả về của pca_fit_svd",
        )
        ev_ref, evr_ref = _ref_eigvals(X_ir)
        check_array(m_s["eigenvalues"], ev_ref, "Trị riêng S^2/(N-1) khớp với chuẩn", atol=1e-6)
        check_array(m_s["explained_variance_ratio"], evr_ref, "Tỷ lệ phương sai giải thích EVR", atol=1e-8)
        W = m_s["components"]
        check_array(W @ W.T, np.eye(4), "Các hàng V^T trực chuẩn W @ W.T == I_4", atol=1e-6)

    def test_pca_transform():
        fn_tr = getattr(module, "pca_transform")
        assert_no_external_lib(fn_tr)
        model_ref = {
            "mean": np.array([1.0, 2.0, 3.0]),
            "components": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        }
        X = np.array([[2.0, 5.0, 1.0], [0.0, 2.0, 6.0]])
        Z = fn_tr(X, model_ref)
        check_array(Z, [[1.0, -2.0], [-1.0, 3.0]], "pca_transform: (X - mean) @ components.T")

    def test_pca_inverse():
        fn_inv = getattr(module, "pca_inverse_transform")
        assert_no_external_lib(fn_inv)
        model_ref = {
            "mean": np.array([1.0, 2.0, 3.0]),
            "components": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        }
        Z = np.array([[1.0, -2.0], [-1.0, 3.0]])
        X_rec = fn_inv(Z, model_ref)
        check_array(X_rec, [[2.0, 2.0, 1.0], [0.0, 2.0, 6.0]], "pca_inverse_transform: Z @ components + mean")

    def test_select_k():
        fn = getattr(module, "select_n_components")
        assert_no_external_lib(fn)
        evr = np.array([0.50, 0.25, 0.15, 0.10])
        check_equal(fn(evr, 0.40), 1, "EVR=[0.5, 0.25, 0.15, 0.1], target=0.40", check_dtype=int)
        check_equal(fn(evr, 0.75), 2, "EVR=[0.5, 0.25, 0.15, 0.1], target=0.75", check_dtype=int)
        check_equal(fn(evr, 0.80), 3, "EVR=[0.5, 0.25, 0.15, 0.1], target=0.80", check_dtype=int)
        check_equal(fn(evr, 0.99), 4, "EVR=[0.5, 0.25, 0.15, 0.1], target=0.99", check_dtype=int)
        X_ir = _load_iris()
        mu, sd = np.mean(X_ir, axis=0), np.std(X_ir, axis=0)
        _, evr_sc = _ref_eigvals((X_ir - mu) / sd)
        check_equal(fn(evr_sc, 0.90), 2, "Iris chuẩn hóa Z-score giữ >= 90% phương sai", check_dtype=int)

    return run_test_suite(
        "CHẤM ĐIỂM NGÀY 5 — GIẢM CHIỀU PCA (THANG 100)",
        [
            ("[Bài 1] center_and_scale", 15, test_center_scale),
            ("[Bài 2] pca_fit_eigh", 20, test_pca_eigh),
            ("[Bài 3] pca_fit_svd", 20, test_pca_svd),
            ("[Bài 4] pca_transform", 15, test_pca_transform),
            ("[Bài 5] pca_inverse_transform", 15, test_pca_inverse),
            ("[Bài 6] select_n_components", 15, test_select_k),
        ],
    )


if __name__ == "__main__":
    s, tot = run_tests()
    sys.exit(0 if s == tot else 1)
