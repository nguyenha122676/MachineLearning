"""
NGÀY 1 (TUẦN 1): BÀI TẬP THỰC HÀNH K-NN HỒI QUY & LINEAR REGRESSION (100% PURE NUMPY)
======================================================================================
Quy định khi làm bài:
- CHỈ được dùng `numpy` và thư viện chuẩn Python (`math`, `csv`, ...).
- KHÔNG import `sklearn`, `scipy`, `pandas`, `torch` vào các hàm làm bài.

Chạy chấm điểm tự động:
  d:\\MachineLearning\\FinalProject\\work\\.venv\\Scripts\\python.exe d:\\MachineLearning\\OnTapThucHanh\\Ngay01_Tuan1_KNN_LinearRegression\\bai_tap_thuc_hanh.py
"""

from Week1.work.vidu_A3 import nearest_idx
from pandas.core.arrays.arrow import dtype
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

from _test_utils import check_array, check_condition, check_dict_keys, check_raises, check_scalar, run_test_suite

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
# BÀI 1 (1.5 điểm): Thêm cột bias (toàn số 1.0) vào bên trái ma trận X
# ==============================================================================
def add_bias_column(X: np.ndarray) -> np.ndarray:
    """
    Nhận mảng X có shape (N,) (1 đặc trưng) hoặc (N, d) (d đặc trưng).
    Trả về mảng float64 có shape (N, d + 1) với cột đầu tiên toàn số 1.0.

    Ví dụ:
        X = np.array([2.0, 4.0]) -> shape (2, 1) -> trả về [[1.0, 2.0], [1.0, 4.0]]
    Gợi ý:
        1. arr = np.asarray(X, dtype=np.float64)
        2. Nếu arr.ndim == 1: arr = arr.reshape(-1, 1)
        3. Ghép np.ones((arr.shape[0], 1), dtype=np.float64) vào bên trái bằng np.hstack
    """
    # TODO: Viết code của bạn dưới đây
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return np.hstack((np.ones((arr.shape[0], 1), dtype=np.float64), arr))
    


# ==============================================================================
# BÀI 2 (1.5 điểm): Tính khoảng cách Euclid từ 1 điểm truy vấn tới toàn bộ tập Train
# ==============================================================================
def euclidean_distances(X_train: np.ndarray, x_query) -> np.ndarray:
    """
    Tính khoảng cách Euclid từ mỗi hàng của X_train tới điểm x_query.
    Đầu vào:
        - X_train: shape (N, d) hoặc (N,)
        - x_query: shape (d,) hoặc scalar (nếu 1 đặc trưng)
    Đầu ra:
        - Mảng 1D float64 có shape (N,)
    Gợi ý:
        X_arr = np.asarray(X_train, dtype=np.float64)
        if X_arr.ndim == 1: X_arr = X_arr.reshape(-1, 1)
        q_arr = np.asarray(x_query, dtype=np.float64).reshape(1, -1)
        return np.linalg.norm(X_arr - q_arr, axis=1)
    """
    # TODO: Viết code của bạn dưới đây
    X_arr = np.asarray(X_train,dtype=np.float64)
    if (np.ndim(X_arr) == 1):
        X_arr = X_arr.reshape(-1,1)
    q_arr = np.asarray(x_query,dtype=np.float64).reshape(1,-1)
    return np.linalg.norm(X_arr-q_arr,axis=1)


# ==============================================================================
# BÀI 3 (2.0 điểm): Dự đoán bằng K-NN Hồi quy (trung bình K hàng xóm gần nhất)
# ==============================================================================
def knn_regress_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, k: int) -> np.ndarray:
    """
    Với mỗi mẫu trong X_test:
        1. Gọi `euclidean_distances(X_train, x_q)` để lấy khoảng cách tới N mẫu train.
        2. Dùng `np.argsort(dists)[:k]` lấy chỉ số của k hàng xóm gần nhất.
        3. Dự đoán bằng trung bình cộng `np.mean(y_arr[nearest_idx])`.
    Đầu vào:
        - X_train: (N, d) hoặc (N,), y_train: (N,)
        - X_test: (M, d) hoặc (M,)
        - k: số nguyên 1 <= k <= N (nếu ngoài khoảng hãy raise ValueError)
    Đầu ra:
        - Mảng 1D float64 shape (M,)
    """
    # TODO: Viết code của bạn dưới đây
    X_tr = np.asarray(X_train,dtype=np.float64)
    if X_tr.ndim == 1:
        X_tr = X_tr.reshape(-1,1)
    y_tr = np.asarray(y_train,dtype=np.float64).ravel()
    X_te = np.asarray(X_test,dtype=np.float64)
    if X_te.ndim == 1:
        X_te = X_te.reshape(-1,1)
    if not (1 <= k <= X_tr.shape[0]):
        raise ValueError("k phải nằm trong khoảng [1, len(X_train)]")
    preds = np.empty(X_te.shape[0],dtype=np.float64)
    for i,xq in enumerate(X_te):
        dists = euclidean_distances(X_tr,xq)
        nearest_idx = np.argsort(dists)[:k]
        preds[i] = np.mean(y_tr[nearest_idx])
    return preds


# ==============================================================================
# BÀI 4 (2.0 điểm): Huấn luyện Linear Regression bằng Normal Equation (OLS + pinv)
# ==============================================================================
def fit_linear_regression_ols(X_train: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    """
    Tìm vector trọng số w = [w0, w1, ..., wd] (shape (d + 1,)) tối thiểu hóa RSS:
        w = pinv(X_bar^T @ X_bar) @ X_bar^T @ y
    Trong đó X_bar = add_bias_column(X_train).
    Lưu ý: PHẢI dùng `np.linalg.pinv` để không bị crash khi X có đa cộng tuyến!
    """
    # TODO: Viết code của bạn dưới đây
    X_bar = add_bias_column(X_train)
    y_arr = np.asarray(y_train,dtype=np.float64).ravel()
    Xt = X_bar.T
    w = np.linalg.pinv(Xt @ X_bar) @ Xt @ y_arr
    return w


# ==============================================================================
# BÀI 5 (1.0 điểm): Dự đoán bằng mô hình Linear Regression đã học
# ==============================================================================
def predict_linear_regression(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    """
    Tính y_hat = add_bias_column(X) @ np.asarray(w, dtype=np.float64).ravel()
    Đầu ra: mảng 1D float64 shape (N,).
    """
    # TODO: Viết code của bạn dưới đây
    X_bar = add_bias_column(X)
    w_arr = np.asarray(w,dtype=np.float64).ravel()
    return X_bar@w_arr


# ==============================================================================
# BÀI 6 (2.0 điểm): Tự cài đặt các độ đo Hồi quy (MSE, RMSE, MAE, R2, RSS)
# ==============================================================================
def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Tính và trả về dict gồm 5 khóa kiểu float:
        - "rss": tổng bình phương sai số sum((y_true - y_pred)^2)
        - "mse": trung bình bình phương sai số mean((y_true - y_pred)^2)
        - "rmse": căn bậc hai của mse
        - "mae": trung bình trị tuyệt đối sai số mean(|y_true - y_pred|)
        - "r2": 1 - rss / sum((y_true - mean(y_true))^2)
          (nếu mẫu số bằng 0: trả về 1.0 nếu rss == 0 else 0.0)
    """
    # TODO: Viết code của bạn dưới đây
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    err = yt - yp
    rss = float(np.sum(err ** 2))
    mse = float(np.mean(err ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(err)))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    if ss_tot == 0.0:
        r2 = 1.0 if rss == 0.0 else 0.0
    else:
        r2 = 1.0 - (rss / ss_tot)
    return {
    "rss": rss,
    "mse": mse,
    "rmse": rmse,
    "mae": mae,
    "r2": r2,
    }

# ==============================================================================
# HỆ THỐNG TEST CASE TỰ ĐỘNG (THANG 10.0)
# ==============================================================================
def _load_sat_gpa():
    p = WORKSPACE_ROOT / "Week1" / "guide" / "SAT_GPA.csv"
    if p.exists():
        rows = []
        with p.open("r", encoding="utf-8-sig") as f:
            reader = csv.reader(f)
            next(reader)  # bỏ header SAT,GPA
            for r in reader:
                if r:
                    rows.append([float(r[0]), float(r[1])])
        arr = np.array(rows, dtype=np.float64)
        return arr[:, 0], arr[:, 1]
    rng = np.random.default_rng(1)
    x = rng.uniform(1600, 2100, 84)
    y = 0.0016 * x + 0.35 + rng.normal(0, 0.15, 84)
    return x, y


def _load_real_estate():
    p = WORKSPACE_ROOT / "Week1" / "guide" / "real_estate.csv"
    if p.exists():
        rows = []
        with p.open("r", encoding="utf-8-sig") as f:
            reader = csv.reader(f)
            next(reader)  # bỏ header
            for r in reader:
                if r:
                    rows.append([float(v) for v in r[1:]])  # bỏ cột No
        arr = np.array(rows, dtype=np.float64)
        return arr[:, :-1], arr[:, -1]
    rng = np.random.default_rng(2)
    X = rng.normal(0, 1, (414, 6))
    y = 30.0 + X @ np.array([2.0, -1.5, -4.0, 3.0, 1.0, 0.5]) + rng.normal(0, 2.0, 414)
    return X, y


def run_tests(module=None):
    if module is None:
        module = sys.modules[__name__]

    def test_add_bias():
        fn = getattr(module, "add_bias_column")
        assert_no_external_lib(fn)
        out1 = fn(np.array([2.0, 5.0]))
        check_array(
            out1,
            [[1.0, 2.0], [1.0, 5.0]],
            "Đầu vào 1D [2.0, 5.0]",
            check_dtype=np.float64,
            hint="Khi X.ndim == 1 nhớ reshape(-1, 1) trước khi hstack cột 1.0.",
        )
        out2 = fn(np.array([[2.0, 3.0], [4.0, 5.0]]))
        check_array(
            out2,
            [[1.0, 2.0, 3.0], [1.0, 4.0, 5.0]],
            "Đầu vào 2D [[2, 3], [4, 5]]",
            check_dtype=np.float64,
        )

    def test_euclidean():
        fn = getattr(module, "euclidean_distances")
        assert_no_external_lib(fn)
        X_t = np.array([[0.0, 0.0], [3.0, 4.0], [1.0, 1.0]])
        d = fn(X_t, np.array([0.0, 0.0]))
        check_array(
            d,
            [0.0, 5.0, np.sqrt(2.0)],
            "Khoảng cách 2D tới [0, 0]",
            hint="Dùng np.linalg.norm(X_arr - q_arr, axis=1).",
        )
        d1d = fn(np.array([1.0, 4.0, 10.0]), 3.0)
        check_array(d1d, [2.0, 1.0, 7.0], "Khoảng cách 1D tới 3.0")

    def test_knn_regress():
        fn = getattr(module, "knn_regress_predict")
        assert_no_external_lib(fn)
        X_tr = np.array([[0.0, 0.0], [1.0, 0.0], [10.0, 10.0], [11.0, 10.0]])
        y_tr = np.array([10.0, 12.0, 50.0, 54.0])
        pred = fn(X_tr, y_tr, np.array([[0.5, 0.0], [10.5, 10.0]]), k=2)
        check_array(pred, [11.0, 52.0], "K-NN k=2 trên 4 điểm mẫu")
        check_raises(
            fn,
            (X_tr, y_tr, np.array([[0.5, 0.0]]), 0),
            {},
            ValueError,
            "Kiểm tra k=0 ngoài khoảng 1..N",
            hint="Phải kiểm tra if k < 1 or k > len(X_tr): raise ValueError.",
        )
        sat, gpa = _load_sat_gpa()
        pred_sat = fn(sat[:64], gpa[:64], sat[64:], k=8)
        check_condition(
            np.asarray(pred_sat).shape == (20,),
            "SAT_GPA shape dự đoán",
            f"shape={np.asarray(pred_sat).shape}",
            "shape=(20,)",
        )
        lo, hi = float(gpa[:64].min()), float(gpa[:64].max())
        check_condition(
            bool(np.all((pred_sat >= lo - 1e-12) & (pred_sat <= hi + 1e-12))),
            "SAT_GPA K-NN nằm trong khoảng [min, max] train",
            f"min={float(np.min(pred_sat)):.4f}, max={float(np.max(pred_sat)):.4f}",
            f"nằm trong [{lo:.4f}, {hi:.4f}]",
        )

    def test_fit_ols():
        fn = getattr(module, "fit_linear_regression_ols")
        assert_no_external_lib(fn)
        X_lin = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 1.0], [3.0, 2.0], [4.0, 0.0]])
        y_lin = 3.0 + 2.0 * X_lin[:, 0] - 5.0 * X_lin[:, 1]
        w = fn(X_lin, y_lin)
        check_array(w, [3.0, 2.0, -5.0], "Nghiệm OLS y = 3 + 2*x1 - 5*x2", atol=1e-6)
        X_col = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0], [4.0, 8.0]])
        y_col = 1.0 + 3.0 * X_col[:, 0]
        w_col = fn(X_col, y_col)
        Xb_col = np.hstack([np.ones((4, 1)), X_col])
        check_array(
            Xb_col @ w_col,
            y_col,
            "Đa cộng tuyến (cột 2 = 2 * cột 1)",
            atol=1e-5,
            hint="Dùng np.linalg.pinv(Xb.T @ Xb) thay cho np.linalg.inv.",
        )

    def test_predict_ols():
        fn = getattr(module, "predict_linear_regression")
        assert_no_external_lib(fn)
        w_t = np.array([1.5, 2.0, -1.0])
        X_t = np.array([[1.0, 2.0], [3.0, 0.0]])
        yp = fn(X_t, w_t)
        check_array(yp, [1.5, 7.5], "Dự đoán tuyến tính với w=[1.5, 2.0, -1.0]")

    def test_metrics():
        fn_m = getattr(module, "regression_metrics")
        assert_no_external_lib(fn_m)
        m = fn_m(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 5.0]))
        check_dict_keys(m, ["rss", "mse", "rmse", "mae", "r2"], "Kiểm tra keys của regression_metrics")
        check_scalar(m["rss"], 4.0, "RSS của [1,2,3] vs [1,2,5]")
        check_scalar(m["mse"], 4.0 / 3.0, "MSE của [1,2,3] vs [1,2,5]")
        check_scalar(m["rmse"], np.sqrt(4.0 / 3.0), "RMSE của [1,2,3] vs [1,2,5]")
        check_scalar(m["mae"], 2.0 / 3.0, "MAE của [1,2,3] vs [1,2,5]")
        check_scalar(m["r2"], 1.0 - 4.0 / 2.0, "R2 của [1,2,3] vs [1,2,5]")
        m_const_ok = fn_m(np.array([5.0, 5.0, 5.0]), np.array([5.0, 5.0, 5.0]))
        check_scalar(m_const_ok["r2"], 1.0, "R2 khi y_true hằng số và đoán trúng")
        m_const_bad = fn_m(np.array([5.0, 5.0, 5.0]), np.array([4.0, 5.0, 6.0]))
        check_scalar(m_const_bad["r2"], 0.0, "R2 khi y_true hằng số và đoán lệch")

    def test_real_estate():
        fn_fit = getattr(module, "fit_linear_regression_ols")
        fn_pred = getattr(module, "predict_linear_regression")
        fn_m = getattr(module, "regression_metrics")
        assert_no_external_lib(fn_fit)
        assert_no_external_lib(fn_pred)
        assert_no_external_lib(fn_m)
        X_re, y_re = _load_real_estate()
        w_re = fn_fit(X_re[:350], y_re[:350])
        pred_re = fn_pred(X_re[350:], w_re)
        m_re = fn_m(y_re[350:], pred_re)
        check_condition(
            m_re["r2"] > 0.4,
            "RealEstate test R2",
            f"R2 = {m_re['r2']:.4f}",
            "R2 > 0.4000",
        )
        return f"R2={m_re['r2']:.3f}"

    return run_test_suite(
        "CHẤM ĐIỂM NGÀY 1 — K-NN HỒI QUY & LINEAR REGRESSION (THANG 100)",
        [
            ("[Bài 1] add_bias_column", 15, test_add_bias),
            ("[Bài 2] euclidean_distances", 15, test_euclidean),
            ("[Bài 3] knn_regress_predict", 20, test_knn_regress),
            ("[Bài 4] fit_linear_regression_ols", 20, test_fit_ols),
            ("[Bài 5] predict_linear_regression", 10, test_predict_ols),
            ("[Bài 6] regression_metrics", 10, test_metrics),
            ("[Bài 7] Integration RealEstate", 10, test_real_estate),
        ],
    )


if __name__ == "__main__":
    s, tot = run_tests()
    sys.exit(0 if s == tot else 1)
