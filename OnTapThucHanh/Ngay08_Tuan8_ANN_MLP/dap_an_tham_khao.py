"""
NGÀY 8 (TUẦN 8): ĐÁP ÁN THAM KHẢO — MẠNG NƠ-RON ANN / MLP (100% PURE NUMPY)
Chạy đối chiếu qua máy chấm tự động:
  d:\\MachineLearning\\FinalProject\\work\\.venv\\Scripts\\python.exe d:\\MachineLearning\\OnTapThucHanh\\Ngay08_Tuan8_ANN_MLP\\dap_an_tham_khao.py
"""

import sys
from pathlib import Path

import numpy as np

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from bai_tap_thuc_hanh import run_tests


def relu(Z: np.ndarray) -> np.ndarray:
    return np.maximum(np.asarray(Z, dtype=np.float64), 0.0)


def relu_backward(dA: np.ndarray, Z: np.ndarray) -> np.ndarray:
    dZ = np.array(dA, dtype=np.float64, copy=True)
    dZ[np.asarray(Z) <= 0.0] = 0.0
    return dZ


def init_ann_params(d0: int, d1: int, C: int, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "W1": 0.01 * rng.standard_normal((d0, d1)),
        "b1": np.zeros((d1, 1), dtype=np.float64),
        "W2": 0.01 * rng.standard_normal((d1, C)),
        "b2": np.zeros((C, 1), dtype=np.float64),
    }


def _softmax_col(Z: np.ndarray) -> np.ndarray:
    Z_shift = Z - np.max(Z, axis=0, keepdims=True)
    e = np.exp(Z_shift)
    return e / np.sum(e, axis=0, keepdims=True)


def ann_forward(X_col: np.ndarray, params: dict):
    X_arr = np.asarray(X_col, dtype=np.float64)
    Z1 = params["W1"].T @ X_arr + params["b1"]
    A1 = relu(Z1)
    Z2 = params["W2"].T @ A1 + params["b2"]
    Yhat = _softmax_col(Z2)
    return Yhat, {"Z1": Z1, "A1": A1, "Z2": Z2}


def ann_loss_and_backward(X_col: np.ndarray, Y_onehot_col: np.ndarray, params: dict, cache: dict, l2: float = 0.0):
    X_arr = np.asarray(X_col, dtype=np.float64)
    Y_arr = np.asarray(Y_onehot_col, dtype=np.float64)
    W1, W2 = params["W1"], params["W2"]
    Z1, A1, Z2 = cache["Z1"], cache["A1"], cache["Z2"]

    N = X_arr.shape[1]
    Yhat = _softmax_col(Z2)
    ce_loss = -np.sum(Y_arr * np.log(np.clip(Yhat, 1e-15, 1.0))) / float(N)
    l2_loss = 0.5 * l2 * (float(np.sum(W1 ** 2)) + float(np.sum(W2 ** 2)))
    loss = float(ce_loss + l2_loss)

    E2 = (Yhat - Y_arr) / float(N)
    dW2 = A1 @ E2.T + l2 * W2
    db2 = np.sum(E2, axis=1, keepdims=True)

    E1_act = W2 @ E2
    E1 = relu_backward(E1_act, Z1)
    dW1 = X_arr @ E1.T + l2 * W1
    db1 = np.sum(E1, axis=1, keepdims=True)

    return loss, {"dW1": dW1, "db1": db1, "dW2": dW2, "db2": db2}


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
    X_arr = np.asarray(X_col, dtype=np.float64)
    y_arr = np.asarray(y_idx, dtype=np.int64).ravel()
    d0, N = X_arr.shape

    Y_oh = np.zeros((C, N), dtype=np.float64)
    Y_oh[y_arr, np.arange(N)] = 1.0

    params = init_ann_params(d0, d1, C, seed=seed)
    losses = []

    for _ in range(epochs):
        _, cache = ann_forward(X_arr, params)
        loss, grads = ann_loss_and_backward(X_arr, Y_oh, params, cache, l2=l2)
        losses.append(loss)

        params["W1"] -= lr * grads["dW1"]
        params["b1"] -= lr * grads["db1"]
        params["W2"] -= lr * grads["dW2"]
        params["b2"] -= lr * grads["db2"]

    return params, losses


def predict_ann(X_col: np.ndarray, params: dict) -> np.ndarray:
    Yhat, _ = ann_forward(X_col, params)
    return np.argmax(Yhat, axis=0)


if __name__ == "__main__":
    score, total = run_tests(sys.modules[__name__])
    sys.exit(0 if score == total else 1)
