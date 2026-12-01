"""
NGÀY 2 (TUẦN 2 & 2B): ĐÁP ÁN THAM KHẢO — NAIVE BAYES (100% PURE NUMPY)
Chạy đối chiếu qua máy chấm tự động:
  d:\\MachineLearning\\FinalProject\\work\\.venv\\Scripts\\python.exe d:\\MachineLearning\\OnTapThucHanh\\Ngay02_Tuan2_NaiveBayes\\dap_an_tham_khao.py
"""

import sys
from pathlib import Path

import numpy as np

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from bai_tap_thuc_hanh import run_tests


def train_test_split_numpy(X: np.ndarray, y: np.ndarray, test_ratio: float = 0.2, seed: int = 42):
    X_arr = np.asarray(X)
    y_arr = np.asarray(y)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X_arr))
    n_test = int(round(len(X_arr) * test_ratio))
    test_idx = idx[:n_test]
    train_idx = idx[n_test:]
    return X_arr[train_idx], X_arr[test_idx], y_arr[train_idx], y_arr[test_idx]


def fit_gaussian_nb(X_train: np.ndarray, y_train: np.ndarray, eps: float = 1e-9) -> dict:
    X_arr = np.asarray(X_train, dtype=np.float64)
    y_arr = np.asarray(y_train)
    classes = np.unique(y_arr)
    C, d = len(classes), X_arr.shape[1]

    priors = np.zeros(C, dtype=np.float64)
    means = np.zeros((C, d), dtype=np.float64)
    vars_ = np.zeros((C, d), dtype=np.float64)

    for i, c in enumerate(classes):
        X_c = X_arr[y_arr == c]
        priors[i] = len(X_c) / float(len(X_arr))
        means[i] = np.mean(X_c, axis=0)
        vars_[i] = np.var(X_c, axis=0) + eps

    return {"classes": classes, "priors": priors, "means": means, "vars": vars_}


def predict_gaussian_nb(X_test: np.ndarray, model: dict) -> np.ndarray:
    X_arr = np.asarray(X_test, dtype=np.float64)
    classes = model["classes"]
    priors = model["priors"]
    means = model["means"]
    vars_ = model["vars"]

    preds = []
    for x in X_arr:
        scores = []
        for i in range(len(classes)):
            log_pdf = -0.5 * np.log(2.0 * np.pi * vars_[i]) - ((x - means[i]) ** 2) / (2.0 * vars_[i])
            scores.append(np.log(priors[i]) + np.sum(log_pdf))
        preds.append(classes[int(np.argmax(scores))])
    return np.array(preds)


def fit_bernoulli_nb(X_train: np.ndarray, y_train: np.ndarray, alpha: float = 1.0) -> dict:
    X_arr = np.asarray(X_train, dtype=np.float64)
    y_arr = np.asarray(y_train)
    classes = np.unique(y_arr)
    C, d = len(classes), X_arr.shape[1]

    priors = np.zeros(C, dtype=np.float64)
    p_mat = np.zeros((C, d), dtype=np.float64)

    for i, c in enumerate(classes):
        X_c = X_arr[y_arr == c]
        priors[i] = len(X_c) / float(len(X_arr))
        p_mat[i] = (np.sum(X_c == 1, axis=0) + alpha) / (len(X_c) + 2.0 * alpha)

    return {"classes": classes, "priors": priors, "feature_probs": p_mat}


def predict_bernoulli_nb(X_test: np.ndarray, model: dict) -> np.ndarray:
    X_arr = np.asarray(X_test, dtype=np.float64)
    classes = model["classes"]
    priors = model["priors"]
    p_mat = model["feature_probs"]

    preds = []
    for x in X_arr:
        scores = []
        for i in range(len(classes)):
            prob = x * p_mat[i] + (1.0 - x) * (1.0 - p_mat[i])
            scores.append(np.log(priors[i]) + np.sum(np.log(np.clip(prob, 1e-12, 1.0))))
        preds.append(classes[int(np.argmax(scores))])
    return np.array(preds)


def fit_multinomial_text_nb(X_train: np.ndarray, y_train: np.ndarray, alpha: float = 1.0) -> dict:
    X_arr = np.asarray(X_train, dtype=np.float64)
    y_arr = np.asarray(y_train)
    classes = np.unique(y_arr)
    C, d = len(classes), X_arr.shape[1]

    priors = np.zeros(C, dtype=np.float64)
    p_mat = np.zeros((C, d), dtype=np.float64)

    for i, c in enumerate(classes):
        X_c = X_arr[y_arr == c]
        priors[i] = len(X_c) / float(len(X_arr))
        p_mat[i] = (np.sum(X_c, axis=0) + alpha) / (np.sum(X_c) + alpha * d)

    return {"classes": classes, "priors": priors, "word_probs": p_mat}


def predict_multinomial_text_nb(X_test: np.ndarray, model: dict) -> np.ndarray:
    X_arr = np.asarray(X_test, dtype=np.float64)
    classes = model["classes"]
    priors = model["priors"]
    p_mat = model["word_probs"]

    preds = []
    for x in X_arr:
        scores = [
            np.log(priors[i]) + np.sum(x * np.log(np.clip(p_mat[i], 1e-12, 1.0)))
            for i in range(len(classes))
        ]
        preds.append(classes[int(np.argmax(scores))])
    return np.array(preds)


def categorical_laplace_prob(col_values_class_k, xi_val, num_categories_M: int, alpha: float = 1.0) -> float:
    arr = np.asarray(col_values_class_k)
    count = int(np.sum(arr == xi_val))
    return float((count + alpha) / (len(arr) + float(num_categories_M) * alpha))


def binary_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, pos_label=1) -> dict:
    yt = np.asarray(y_true).ravel()
    yp = np.asarray(y_pred).ravel()
    tp = int(np.sum((yt == pos_label) & (yp == pos_label)))
    fp = int(np.sum((yt != pos_label) & (yp == pos_label)))
    fn = int(np.sum((yt == pos_label) & (yp != pos_label)))
    tn = int(np.sum((yt != pos_label) & (yp != pos_label)))

    acc = float((tp + tn) / len(yt)) if len(yt) > 0 else 0.0
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    cm = np.array([[tn, fp], [fn, tp]], dtype=np.int64)
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "confusion_matrix": cm}


if __name__ == "__main__":
    score, total = run_tests(sys.modules[__name__])
    sys.exit(0 if score == total else 1)
