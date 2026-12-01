"""
NGÀY 4 (TUẦN 4): ĐÁP ÁN THAM KHẢO — MULTICLASS SOFTMAX REGRESSION (100% PURE NUMPY)
Chạy đối chiếu qua máy chấm tự động:
  d:\\MachineLearning\\FinalProject\\work\\.venv\\Scripts\\python.exe d:\\MachineLearning\\OnTapThucHanh\\Ngay04_Tuan4_Multiclass_Softmax\\dap_an_tham_khao.py
"""

import sys
from pathlib import Path

import numpy as np

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from bai_tap_thuc_hanh import run_tests


def encode_labels(y):
    classes, y_idx = np.unique(np.asarray(y).ravel(), return_inverse=True)
    return y_idx.astype(np.int64), classes


def one_hot_encode(y_idx: np.ndarray, num_classes: int) -> np.ndarray:
    idx = np.asarray(y_idx, dtype=np.int64).ravel()
    Y = np.zeros((len(idx), num_classes), dtype=np.float64)
    Y[np.arange(len(idx)), idx] = 1.0
    return Y


def softmax_stable(Z: np.ndarray) -> np.ndarray:
    Z_arr = np.asarray(Z, dtype=np.float64)
    ax = 0 if Z_arr.ndim == 1 else 1
    Z_shift = Z_arr - np.max(Z_arr, axis=ax, keepdims=True)
    exp_Z = np.exp(Z_shift)
    return exp_Z / np.sum(exp_Z, axis=ax, keepdims=True)


def categorical_cross_entropy(Y_onehot: np.ndarray, P: np.ndarray) -> float:
    Y_arr = np.asarray(Y_onehot, dtype=np.float64)
    P_clip = np.clip(np.asarray(P, dtype=np.float64), 1e-15, 1.0)
    return float(-np.sum(Y_arr * np.log(P_clip)) / len(Y_arr))


def softmax_loss_and_grad(X: np.ndarray, Y_onehot: np.ndarray, W: np.ndarray, b: np.ndarray, l2: float = 0.0):
    X_arr = np.asarray(X, dtype=np.float64)
    Y_arr = np.asarray(Y_onehot, dtype=np.float64)
    W_arr = np.asarray(W, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)

    N = len(X_arr)
    P = softmax_stable(X_arr @ W_arr + b_arr)
    loss = categorical_cross_entropy(Y_arr, P) + 0.5 * l2 * float(np.sum(W_arr * W_arr))
    diff = (P - Y_arr) / N
    dW = X_arr.T @ diff + l2 * W_arr
    db = np.sum(diff, axis=0)
    return loss, dW, db


def fit_softmax_minibatch(
    X_train: np.ndarray,
    y_train: np.ndarray,
    lr: float = 0.1,
    epochs: int = 300,
    batch_size: int = 32,
    l2: float = 0.0,
    seed: int = 42,
):
    X_arr = np.asarray(X_train, dtype=np.float64)
    N, d = X_arr.shape
    y_idx, classes = encode_labels(y_train)
    C = len(classes)
    Y = one_hot_encode(y_idx, C)

    W = np.zeros((d, C), dtype=np.float64)
    b = np.zeros(C, dtype=np.float64)
    rng = np.random.default_rng(seed)
    losses = []

    for _ in range(epochs):
        perm = rng.permutation(N)
        for start in range(0, N, batch_size):
            batch = perm[start:start + batch_size]
            _, dW, db = softmax_loss_and_grad(X_arr[batch], Y[batch], W, b, l2=l2)
            W -= lr * dW
            b -= lr * db
        full_loss, _, _ = softmax_loss_and_grad(X_arr, Y, W, b, l2=l2)
        losses.append(full_loss)

    return W, b, classes, losses


def predict_softmax(X: np.ndarray, W: np.ndarray, b: np.ndarray, classes: np.ndarray) -> np.ndarray:
    X_arr = np.asarray(X, dtype=np.float64)
    P = softmax_stable(X_arr @ W + b)
    idx = np.argmax(P, axis=1)
    return np.asarray(classes)[idx]


def multiclass_macro_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    yt = np.asarray(y_true).ravel()
    yp = np.asarray(y_pred).ravel()
    classes = np.unique(np.concatenate([yt, yp]))
    C = len(classes)

    cm = np.zeros((C, C), dtype=np.int64)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    for t, p in zip(yt, yp):
        cm[class_to_idx[t], class_to_idx[p]] += 1

    precs, recs, f1s = [], [], []
    for c in range(C):
        tp = cm[c, c]
        fp = np.sum(cm[:, c]) - tp
        fn = np.sum(cm[c, :]) - tp
        p_c = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        r_c = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f_c = float(2.0 * p_c * r_c / (p_c + r_c)) if (p_c + r_c) > 0 else 0.0
        precs.append(p_c)
        recs.append(r_c)
        f1s.append(f_c)

    return {
        "accuracy": float(np.mean(yt == yp)),
        "macro_precision": float(np.mean(precs)),
        "macro_recall": float(np.mean(recs)),
        "macro_f1": float(np.mean(f1s)),
        "confusion_matrix": cm,
        "classes": classes,
    }


if __name__ == "__main__":
    score, total = run_tests(sys.modules[__name__])
    sys.exit(0 if score == total else 1)
