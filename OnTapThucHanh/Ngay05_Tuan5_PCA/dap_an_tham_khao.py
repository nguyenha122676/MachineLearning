"""
NGÀY 5 (TUẦN 5): ĐÁP ÁN THAM KHẢO — GIẢM CHIỀU PCA (100% PURE NUMPY)
Chạy đối chiếu qua máy chấm tự động:
  d:\\MachineLearning\\FinalProject\\work\\.venv\\Scripts\\python.exe d:\\MachineLearning\\OnTapThucHanh\\Ngay05_Tuan5_PCA\\dap_an_tham_khao.py
"""

import sys
from pathlib import Path

import numpy as np

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from bai_tap_thuc_hanh import run_tests


def center_and_scale(X_train: np.ndarray, X_test: np.ndarray, scale: bool = True):
    X_tr = np.asarray(X_train, dtype=np.float64)
    X_te = np.asarray(X_test, dtype=np.float64)
    mean = np.mean(X_tr, axis=0)
    if scale:
        raw_std = np.std(X_tr, axis=0)
        std = np.where(raw_std == 0.0, 1.0, raw_std)
    else:
        std = np.ones(X_tr.shape[1], dtype=np.float64)
    return (X_tr - mean) / std, (X_te - mean) / std, mean, std


def pca_fit_eigh(X_train: np.ndarray, n_components=None) -> dict:
    X_tr = np.asarray(X_train, dtype=np.float64)
    N, d = X_tr.shape
    mean = np.mean(X_tr, axis=0)
    X_c = X_tr - mean

    cov = (X_c.T @ X_c) / float(N - 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    # eigh trả về tăng dần -> đảo ngược thành giảm dần
    eigvals = np.maximum(eigvals[::-1], 0.0)
    eigvecs = eigvecs[:, ::-1]

    total = float(np.sum(eigvals))
    evr = eigvals / total if total > 0 else np.zeros_like(eigvals)
    k = d if n_components is None else int(n_components)

    return {
        "mean": mean,
        "components": eigvecs[:, :k].T,
        "eigenvalues": eigvals[:k],
        "explained_variance_ratio": evr[:k],
    }


def pca_fit_svd(X_train: np.ndarray, n_components=None) -> dict:
    X_tr = np.asarray(X_train, dtype=np.float64)
    N = X_tr.shape[0]
    mean = np.mean(X_tr, axis=0)
    X_c = X_tr - mean

    _, S, Vt = np.linalg.svd(X_c, full_matrices=False)
    all_eigvals = (S ** 2) / float(N - 1)
    total = float(np.sum(all_eigvals))
    evr = all_eigvals / total if total > 0 else np.zeros_like(all_eigvals)
    k = len(S) if n_components is None else int(n_components)

    return {
        "mean": mean,
        "components": Vt[:k],
        "eigenvalues": all_eigvals[:k],
        "explained_variance_ratio": evr[:k],
    }


def pca_transform(X: np.ndarray, pca_model: dict) -> np.ndarray:
    X_arr = np.asarray(X, dtype=np.float64)
    return (X_arr - pca_model["mean"]) @ pca_model["components"].T


def pca_inverse_transform(Z: np.ndarray, pca_model: dict) -> np.ndarray:
    Z_arr = np.asarray(Z, dtype=np.float64)
    return Z_arr @ pca_model["components"] + pca_model["mean"]


def select_n_components(explained_variance_ratio: np.ndarray, target_variance: float = 0.80) -> int:
    evr = np.asarray(explained_variance_ratio, dtype=np.float64).ravel()
    cum = np.cumsum(evr)
    hits = np.flatnonzero(cum >= target_variance)
    if len(hits) == 0:
        return len(evr)
    return int(hits[0] + 1)


if __name__ == "__main__":
    score, total = run_tests(sys.modules[__name__])
    sys.exit(0 if score == total else 1)
