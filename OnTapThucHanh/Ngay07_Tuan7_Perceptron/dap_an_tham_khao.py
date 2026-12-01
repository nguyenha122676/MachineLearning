"""
NGÀY 7 (TUẦN 7): ĐÁP ÁN THAM KHẢO — PERCEPTRON PLA & POCKET (100% PURE NUMPY)
Chạy đối chiếu qua máy chấm tự động:
  d:\\MachineLearning\\FinalProject\\work\\.venv\\Scripts\\python.exe d:\\MachineLearning\\OnTapThucHanh\\Ngay07_Tuan7_Perceptron\\dap_an_tham_khao.py
"""

import sys
from pathlib import Path

import numpy as np

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from bai_tap_thuc_hanh import run_tests


def to_pm_one(y, pos_label) -> np.ndarray:
    y_arr = np.asarray(y).ravel()
    return np.where(y_arr == pos_label, 1, -1).astype(np.int64)


def perceptron_predict_raw(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    X_arr = np.asarray(X, dtype=np.float64)
    w_arr = np.asarray(w, dtype=np.float64).ravel()
    z = X_arr @ w_arr + float(b)
    return np.where(z >= 0.0, 1, -1).astype(np.int64)


def count_misclassified(X: np.ndarray, y_pm: np.ndarray, w: np.ndarray, b: float) -> int:
    pred = perceptron_predict_raw(X, w, b)
    y_arr = np.asarray(y_pm, dtype=np.int64).ravel()
    return int(np.sum(pred != y_arr))


def fit_perceptron_pla(
    X_train: np.ndarray,
    y_pm: np.ndarray,
    eta: float = 1.0,
    max_epochs: int = 500,
    seed: int = 42,
):
    X_arr = np.asarray(X_train, dtype=np.float64)
    y_arr = np.asarray(y_pm, dtype=np.int64).ravel()
    N, d = X_arr.shape

    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    best_w = w.copy()
    best_b = b
    min_err = count_misclassified(X_arr, y_arr, w, b)
    n_updates = 0
    rng = np.random.default_rng(seed)

    if min_err == 0:
        return w, float(b), 0, True

    for _ in range(max_epochs):
        for i in rng.permutation(N):
            xi = X_arr[i]
            pred_i = 1 if (float(xi @ w) + b) >= 0.0 else -1
            if pred_i != y_arr[i]:
                w += eta * y_arr[i] * xi
                b += eta * float(y_arr[i])
                n_updates += 1

        err = count_misclassified(X_arr, y_arr, w, b)
        if err < min_err:
            min_err = err
            best_w = w.copy()
            best_b = b
        if err == 0:
            return w, float(b), n_updates, True

    return best_w, float(best_b), n_updates, False


def decision_boundary_2d(w: np.ndarray, b: float, x1_vals: np.ndarray) -> np.ndarray:
    w_arr = np.asarray(w, dtype=np.float64).ravel()
    if abs(w_arr[1]) < 1e-12:
        raise ValueError("Đường thẳng đứng, w[1] gần 0!")
    x1 = np.asarray(x1_vals, dtype=np.float64)
    return -(w_arr[0] * x1 + float(b)) / w_arr[1]


if __name__ == "__main__":
    score, total = run_tests(sys.modules[__name__])
    sys.exit(0 if score == total else 1)
