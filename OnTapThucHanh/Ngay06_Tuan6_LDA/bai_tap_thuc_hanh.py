"""
NGÀY 6 (TUẦN 6): BÀI TẬP THỰC HÀNH PHÂN TÍCH PHÂN BIỆT TUYẾN TÍNH LDA (100% PURE NUMPY)
========================================================================================
Quy định khi làm bài:
- CHỈ được dùng `numpy` và thư viện chuẩn Python (`csv`, `math`, ...).
- KHÔNG import `sklearn`, `scipy`, `pandas`, `torch` vào các hàm làm bài.

Chạy chấm điểm tự động:
  d:\\MachineLearning\\FinalProject\\work\\.venv\\Scripts\\python.exe d:\\MachineLearning\\OnTapThucHanh\\Ngay06_Tuan6_LDA\\bai_tap_thuc_hanh.py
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

from _test_utils import check_array, check_condition, check_equal, check_raises, check_scalar, run_test_suite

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
# BÀI 1 (1.5 điểm): Tính vector trung bình từng lớp và trung bình toàn cục
# ==============================================================================
def compute_class_means(X: np.ndarray, y: np.ndarray):
    """
    Trả về tuple 4 phần tử:
        - `classes`: mảng các nhãn duy nhất (C,)
        - `overall_mean`: vector trung bình toàn bộ X, shape (d,)
        - `class_means`: ma trận trung bình từng lớp, shape (C, d)
        - `class_counts`: mảng số lượng mẫu mỗi lớp, shape (C,) dtype int64
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm compute_class_means")


# ==============================================================================
# BÀI 2 (2.0 điểm): Tính ma trận phân tán nội lớp S_W (Within-class scatter)
# ==============================================================================
def compute_scatter_within(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Tính S_W = sum_{c} (X_c - mu_c)^T @ (X_c - mu_c), shape (d, d) dtype float64.
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm compute_scatter_within")


# ==============================================================================
# BÀI 3 (2.0 điểm): Tính ma trận phân tán liên lớp S_B (Between-class scatter)
# ==============================================================================
def compute_scatter_between(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Tính S_B = sum_{c} N_c * outer(mu_c - overall_mean, mu_c - overall_mean),
    shape (d, d) dtype float64.
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm compute_scatter_between")


# ==============================================================================
# BÀI 4 (2.5 điểm): Huấn luyện LDA tìm ma trận chiếu W (shape (d, k))
# ==============================================================================
def lda_fit(X_train: np.ndarray, y_train: np.ndarray, n_components=None, reg: float = 1e-6):
    """
    Các bước:
        1. Tính S_W và S_B trên (X_train, y_train).
        2. Số chiều tối đa hợp lệ: max_k = min(d, C - 1).
           Nếu n_components is None -> k = max_k; ngược lại kiểm tra 1 <= n_components <= max_k.
        3. Giải eigvals, eigvecs = np.linalg.eig(np.linalg.inv(S_W + reg * np.eye(d)) @ S_B).
        4. Lấy phần thực: eigvals = eigvals.real, eigvecs = eigvecs.real.
        5. Sắp giảm dần theo eigvals: order = np.argsort(eigvals)[::-1].
        6. Lấy k cột đầu: W = eigvecs[:, order[:k]] và chuẩn hóa mỗi cột về chuẩn L2 = 1.0.
    Trả về `(W, eigvals[order[:k]])` với W shape (d, k).
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm lda_fit")


# ==============================================================================
# BÀI 5 (1.0 điểm): Chiếu dữ liệu sang không gian LDA
# ==============================================================================
def lda_transform(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    """
    Trả về `np.asarray(X, dtype=np.float64) @ np.asarray(W, dtype=np.float64)` (shape (N, k)).
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm lda_transform")


# ==============================================================================
# BÀI 6 (1.0 điểm): Tính tỷ số Fisher cho bài toán 2 lớp trên trục 1D
# ==============================================================================
def fisher_ratio_2class(z_1d: np.ndarray, y: np.ndarray) -> float:
    """
    Cho vector chiếu 1D `z_1d` (shape (N,)) và nhãn `y` gồm đúng 2 lớp:
        J = (mu_1 - mu_2)^2 / (var_1 + var_2)
    (dùng np.var với ddof=0; nếu mẫu số == 0 -> trả về 0.0 nếu tử số == 0 else float("inf")).
    """
    # TODO: Viết code của bạn dưới đây
    raise NotImplementedError("Bạn chưa viết hàm fisher_ratio_2class")


# ==============================================================================
# HỆ THỐNG TEST CASE TỰ ĐỘNG (THANG 10.0)
# ==============================================================================
def _load_iris():
    p = WORKSPACE_ROOT / "week6" / "iris.csv"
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
    rng = np.random.default_rng(6)
    X = np.vstack([rng.normal(0, 0.3, (50, 4)), rng.normal(3, 0.3, (50, 4)), rng.normal(6, 0.3, (50, 4))])
    y = np.array(["Setosa"] * 50 + ["Versicolor"] * 50 + ["Virginica"] * 50)
    return X, y


def run_tests(module=None):
    if module is None:
        module = sys.modules[__name__]

    def test_means():
        fn = getattr(module, "compute_class_means")
        assert_no_external_lib(fn)
        X = np.array([[0.0, 2.0], [2.0, 4.0], [10.0, 0.0], [12.0, 2.0]])
        y = np.array(["A", "A", "B", "B"])
        cls, ov, cm, cnt = fn(X, y)
        check_equal(cls, ["A", "B"], "classes")
        check_array(ov, [6.0, 2.0], "overall_mean")
        check_array(cm, [[1.0, 3.0], [11.0, 1.0]], "class_means")
        check_equal(cnt, [2, 2], "class_counts", check_dtype=np.int64)

    def test_sw():
        fn = getattr(module, "compute_scatter_within")
        assert_no_external_lib(fn)
        X = np.array([[0.0, 0.0], [2.0, 0.0], [10.0, 2.0], [10.0, 4.0]])
        y = np.array([0, 0, 1, 1])
        SW = fn(X, y)
        check_array(SW, [[2.0, 0.0], [0.0, 2.0]], "Ma trận phân tán nội lớp S_W")

    def test_sb():
        fn = getattr(module, "compute_scatter_between")
        assert_no_external_lib(fn)
        X = np.array([[0.0, 0.0], [2.0, 0.0], [4.0, 0.0], [6.0, 0.0]])
        y = np.array([0, 0, 1, 1])
        SB = fn(X, y)
        check_array(SB, [[16.0, 0.0], [0.0, 0.0]], "Ma trận phân tán liên lớp S_B")

    def test_lda_fit():
        fn = getattr(module, "lda_fit")
        assert_no_external_lib(fn)
        X_ir, y_ir = _load_iris()
        W_ir, eig_ir = fn(X_ir, y_ir, n_components=None)
        check_condition(W_ir.shape == (4, 2), "Shape của W trên Iris 3 lớp", f"shape={W_ir.shape}", "shape=(4, 2)")
        check_condition(
            float(eig_ir[0]) >= float(eig_ir[1]) > 0.0,
            "Trị riêng giảm dần và dương",
            f"eigvals={eig_ir}",
            "eig[0] >= eig[1] > 0",
        )
        check_array(np.linalg.norm(W_ir, axis=0), [1.0, 1.0], "Chuẩn L2 từng cột của W bằng 1.0", atol=1e-5)
        check_raises(
            fn,
            (X_ir, y_ir, 3),
            {},
            ValueError,
            "n_components=3 với 3 lớp vượt quá C - 1 = 2",
            hint="Kiểm tra n_components <= min(d, C - 1), nếu vượt phải raise ValueError.",
        )

    def test_lda_transform():
        fn_tr = getattr(module, "lda_transform")
        assert_no_external_lib(fn_tr)
        X = np.array([[1.0, 2.0, 3.0], [4.0, 0.0, -1.0]])
        W = np.array([[1.0, 0.0], [0.0, 2.0], [1.0, -1.0]])
        Z = fn_tr(X, W)
        check_array(Z, [[4.0, 1.0], [3.0, 1.0]], "lda_transform thực hiện X @ W")

    def test_fisher_ratio():
        fn_f = getattr(module, "fisher_ratio_2class")
        assert_no_external_lib(fn_f)
        z = np.array([0.0, 2.0, 10.0, 12.0])
        y = np.array([0, 0, 1, 1])
        check_scalar(fn_f(z, y), 50.0, "Tỷ số Fisher mẫu 1D [0,2] vs [10,12]")
        check_scalar(fn_f(np.array([1.0, 1.0, 1.0, 1.0]), y), 0.0, "Tỷ số Fisher khi tử=0 và mẫu=0")

    def test_lda_vs_pca():
        fn_fit = getattr(module, "lda_fit")
        fn_tr = getattr(module, "lda_transform")
        fn_f = getattr(module, "fisher_ratio_2class")
        assert_no_external_lib(fn_fit)
        assert_no_external_lib(fn_tr)
        assert_no_external_lib(fn_f)

        rng = np.random.default_rng(12)
        x1 = np.column_stack([rng.uniform(-10, 10, 60), rng.normal(0.0, 0.2, 60)])
        x2 = np.column_stack([rng.uniform(-10, 10, 60), rng.normal(2.0, 0.2, 60)])
        X_2 = np.vstack([x1, x2])
        y_2 = np.array([0] * 60 + [1] * 60)

        W_lda, _ = fn_fit(X_2, y_2, n_components=1)
        z_lda = fn_tr(X_2, W_lda).ravel()
        Xc = X_2 - X_2.mean(axis=0)
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        z_pca = (Xc @ Vt[0]).ravel()

        j_lda = fn_f(z_lda, y_2)
        j_pca = fn_f(z_pca, y_2)
        check_condition(
            j_lda > j_pca * 10.0,
            "LDA vượt trội PCA trên 2 dải song song",
            f"J_LDA = {j_lda:.2f}, J_PCA = {j_pca:.4f}",
            f"J_LDA > 10 * J_PCA ({j_pca * 10.0:.2f})",
        )

        X_ir, y_ir = _load_iris()
        W_ir, _ = fn_fit(X_ir, y_ir, n_components=2)
        Z_ir = fn_tr(X_ir, W_ir)
        m0 = np.mean(Z_ir[y_ir == "Setosa"], axis=0)
        m1 = np.mean(Z_ir[y_ir == "Versicolor"], axis=0)
        m2 = np.mean(Z_ir[y_ir == "Virginica"], axis=0)
        d01 = float(np.linalg.norm(m0 - m1))
        d12 = float(np.linalg.norm(m1 - m2))
        check_condition(
            d01 > 1.0 and d12 > 0.5,
            "Khoảng cách tâm 3 lớp Iris sau LDA",
            f"dist(0,1)={d01:.3f}, dist(1,2)={d12:.3f}",
            "dist(0,1) > 1.0 và dist(1,2) > 0.5",
        )
        return f"J_LDA={j_lda:.1f} >> J_PCA={j_pca:.3f}"

    return run_test_suite(
        "CHẤM ĐIỂM NGÀY 6 — PHÂN TÍCH PHÂN BIỆT TUYẾN TÍNH LDA (THANG 100)",
        [
            ("[Bài 1] compute_class_means", 15, test_means),
            ("[Bài 2] compute_scatter_within", 15, test_sw),
            ("[Bài 3] compute_scatter_between", 15, test_sb),
            ("[Bài 4] lda_fit", 20, test_lda_fit),
            ("[Bài 5] lda_transform", 10, test_lda_transform),
            ("[Bài 6] fisher_ratio_2class", 15, test_fisher_ratio),
            ("[Bài 7] Integration LDA vs PCA & Iris", 10, test_lda_vs_pca),
        ],
    )


if __name__ == "__main__":
    s, tot = run_tests()
    sys.exit(0 if s == tot else 1)
