"""
NGÀY 1 (TUẦN 1): ĐÁP ÁN THAM KHẢO — K-NN HỒI QUY & LINEAR REGRESSION (100% PURE NUMPY)
Chạy đối chiếu qua máy chấm tự động:
  d:\\MachineLearning\\FinalProject\\work\\.venv\\Scripts\\python.exe d:\\MachineLearning\\OnTapThucHanh\\Ngay01_Tuan1_KNN_LinearRegression\\dap_an_tham_khao.py
"""

import sys
from pathlib import Path

import numpy as np

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from bai_tap_thuc_hanh import run_tests


def add_bias_column(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    ones = np.ones((arr.shape[0], 1), dtype=np.float64)
    return np.hstack([ones, arr])


def euclidean_distances(X_train: np.ndarray, x_query) -> np.ndarray:
    X_arr = np.asarray(X_train, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(-1, 1)
    q_arr = np.asarray(x_query, dtype=np.float64).reshape(1, -1)
    return np.linalg.norm(X_arr - q_arr, axis=1)


def knn_regress_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, k: int) -> np.ndarray:
    X_tr = np.asarray(X_train, dtype=np.float64)
    if X_tr.ndim == 1:
        X_tr = X_tr.reshape(-1, 1)
    y_tr = np.asarray(y_train, dtype=np.float64).ravel()
    X_te = np.asarray(X_test, dtype=np.float64)
    if X_te.ndim == 1:
        X_te = X_te.reshape(-1, 1)

    if not 1 <= k <= len(X_tr):
        raise ValueError(f"k={k} phải nằm trong [1, {len(X_tr)}]")

    preds = np.empty(len(X_te), dtype=np.float64)
    for i, x_q in enumerate(X_te):
        dists = euclidean_distances(X_tr, x_q)
        nearest_idx = np.argsort(dists)[:k]
        preds[i] = np.mean(y_tr[nearest_idx])
    return preds


def fit_linear_regression_ols(X_train: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    Xb = add_bias_column(X_train)
    y_arr = np.asarray(y_train, dtype=np.float64).ravel()
    # Dùng pinv để giải được cả khi Xb^T @ Xb suy biến (đa cộng tuyến)
    return np.linalg.pinv(Xb.T @ Xb) @ Xb.T @ y_arr


def predict_linear_regression(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    Xb = add_bias_column(X)
    w_arr = np.asarray(w, dtype=np.float64).ravel()
    return Xb @ w_arr


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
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
        r2 = float(1.0 - rss / ss_tot)
    return {"rss": rss, "mse": mse, "rmse": rmse, "mae": mae, "r2": r2}


if __name__ == "__main__":
    score, total = run_tests(sys.modules[__name__])
    sys.exit(0 if score == total else 1)
