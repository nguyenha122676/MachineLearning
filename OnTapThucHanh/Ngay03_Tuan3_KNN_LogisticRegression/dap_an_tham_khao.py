"""
NGÀY 3 (TUẦN 3): ĐÁP ÁN THAM KHẢO — K-NN PHÂN LOẠI & LOGISTIC REGRESSION (100% PURE NUMPY)
Chạy đối chiếu qua máy chấm tự động:
  d:\\MachineLearning\\FinalProject\\work\\.venv\\Scripts\\python.exe d:\\MachineLearning\\OnTapThucHanh\\Ngay03_Tuan3_KNN_LogisticRegression\\dap_an_tham_khao.py
"""

import sys
from pathlib import Path

import numpy as np

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from bai_tap_thuc_hanh import run_tests


def knn_classify_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, k: int) -> np.ndarray:
    X_tr = np.asarray(X_train, dtype=np.float64)
    if X_tr.ndim == 1:
        X_tr = X_tr.reshape(-1, 1)
    y_tr = np.asarray(y_train).ravel()
    X_te = np.asarray(X_test, dtype=np.float64)
    if X_te.ndim == 1:
        X_te = X_te.reshape(-1, 1)

    if not 1 <= k <= len(X_tr):
        raise ValueError(f"k={k} phải nằm trong [1, {len(X_tr)}]")

    preds = []
    for x_q in X_te:
        dists = np.linalg.norm(X_tr - x_q, axis=1)
        nearest_idx = np.argsort(dists)[:k]
        vals, counts = np.unique(y_tr[nearest_idx], return_counts=True)
        preds.append(vals[int(np.argmax(counts))])
    return np.array(preds)


def standardize_no_leak(X_train: np.ndarray, X_test: np.ndarray):
    X_tr = np.asarray(X_train, dtype=np.float64)
    X_te = np.asarray(X_test, dtype=np.float64)
    mean = np.mean(X_tr, axis=0)
    raw_std = np.std(X_tr, axis=0)
    std = np.where(raw_std == 0.0, 1.0, raw_std)
    return (X_tr - mean) / std, (X_te - mean) / std, mean, std


def sigmoid(z):
    z_arr = np.asarray(z, dtype=np.float64)
    z_clip = np.clip(z_arr, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def binary_cross_entropy(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), 1e-15, 1.0 - 1e-15)
    return float(-np.mean(yt * np.log(p) + (1.0 - yt) * np.log(1.0 - p)))


def fit_logistic_gd(X_train: np.ndarray, y_train: np.ndarray, lr: float = 0.1, epochs: int = 1000, l2: float = 0.0):
    X_arr = np.asarray(X_train, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(-1, 1)
    y_arr = np.asarray(y_train, dtype=np.float64).ravel()
    N, d = X_arr.shape

    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    losses = []

    for _ in range(epochs):
        p = sigmoid(X_arr @ w + b)
        loss = binary_cross_entropy(y_arr, p) + 0.5 * l2 * float(np.sum(w ** 2))
        losses.append(loss)

        diff = p - y_arr
        dW = (X_arr.T @ diff) / N + l2 * w
        db = float(np.mean(diff))
        w -= lr * dW
        b -= lr * db

    return w, float(b), losses


def predict_logistic(X: np.ndarray, w: np.ndarray, b: float, threshold: float = 0.5):
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(-1, 1)
    w_arr = np.asarray(w, dtype=np.float64).ravel()
    probs = sigmoid(X_arr @ w_arr + b)
    y_pred = (probs >= threshold).astype(np.int64)
    return y_pred, probs


if __name__ == "__main__":
    score, total = run_tests(sys.modules[__name__])
    sys.exit(0 if score == total else 1)
