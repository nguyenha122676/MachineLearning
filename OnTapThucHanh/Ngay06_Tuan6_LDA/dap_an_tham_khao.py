"""
NGÀY 6 (TUẦN 6): ĐÁP ÁN THAM KHẢO — PHÂN TÍCH PHÂN BIỆT TUYẾN TÍNH LDA (100% PURE NUMPY)
Chạy đối chiếu qua máy chấm tự động:
  d:\\MachineLearning\\FinalProject\\work\\.venv\\Scripts\\python.exe d:\\MachineLearning\\OnTapThucHanh\\Ngay06_Tuan6_LDA\\dap_an_tham_khao.py
"""

import sys
from pathlib import Path

import numpy as np

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from bai_tap_thuc_hanh import run_tests


def compute_class_means(X: np.ndarray, y: np.ndarray):
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y).ravel()
    classes = np.unique(y_arr)
    overall_mean = np.mean(X_arr, axis=0)

    class_means = np.zeros((len(classes), X_arr.shape[1]), dtype=np.float64)
    class_counts = np.zeros(len(classes), dtype=np.int64)
    for i, c in enumerate(classes):
        X_c = X_arr[y_arr == c]
        class_means[i] = np.mean(X_c, axis=0)
        class_counts[i] = len(X_c)

    return classes, overall_mean, class_means, class_counts


def compute_scatter_within(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y).ravel()
    classes, _, class_means, _ = compute_class_means(X_arr, y_arr)
    d = X_arr.shape[1]
    S_W = np.zeros((d, d), dtype=np.float64)
    for i, c in enumerate(classes):
        X_c = X_arr[y_arr == c] - class_means[i]
        S_W += X_c.T @ X_c
    return S_W


def compute_scatter_between(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y).ravel()
    classes, overall_mean, class_means, class_counts = compute_class_means(X_arr, y_arr)
    d = X_arr.shape[1]
    S_B = np.zeros((d, d), dtype=np.float64)
    for i in range(len(classes)):
        diff = class_means[i] - overall_mean
        S_B += float(class_counts[i]) * np.outer(diff, diff)
    return S_B


def lda_fit(X_train: np.ndarray, y_train: np.ndarray, n_components=None, reg: float = 1e-6):
    X_arr = np.asarray(X_train, dtype=np.float64)
    y_arr = np.asarray(y_train).ravel()
    classes = np.unique(y_arr)
    C, d = len(classes), X_arr.shape[1]
    max_k = min(d, C - 1)
    if max_k < 1:
        raise ValueError("Cần ít nhất 2 lớp để chạy LDA.")
    k = max_k if n_components is None else int(n_components)
    if not 1 <= k <= max_k:
        raise ValueError(f"n_components={k} phải nằm trong [1, {max_k}] (tối đa C - 1).")

    S_W = compute_scatter_within(X_arr, y_arr)
    S_B = compute_scatter_between(X_arr, y_arr)
    mat = np.linalg.inv(S_W + reg * np.eye(d)) @ S_B
    eigvals, eigvecs = np.linalg.eig(mat)

    eigvals = eigvals.real
    eigvecs = eigvecs.real
    order = np.argsort(eigvals)[::-1][:k]
    W = eigvecs[:, order].copy()
    for j in range(k):
        norm_j = np.linalg.norm(W[:, j])
        if norm_j > 0:
            W[:, j] /= norm_j
    return W, eigvals[order]


def lda_transform(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    return np.asarray(X, dtype=np.float64) @ np.asarray(W, dtype=np.float64)


def fisher_ratio_2class(z_1d: np.ndarray, y: np.ndarray) -> float:
    z = np.asarray(z_1d, dtype=np.float64).ravel()
    y_arr = np.asarray(y).ravel()
    classes = np.unique(y_arr)
    if len(classes) != 2:
        raise ValueError("fisher_ratio_2class yêu cầu đúng 2 lớp.")
    z0 = z[y_arr == classes[0]]
    z1 = z[y_arr == classes[1]]
    num = float((np.mean(z0) - np.mean(z1)) ** 2)
    denom = float(np.var(z0, ddof=0) + np.var(z1, ddof=0))
    if denom == 0.0:
        return 0.0 if num == 0.0 else float("inf")
    return num / denom


if __name__ == "__main__":
    score, total = run_tests(sys.modules[__name__])
    sys.exit(0 if score == total else 1)
