"""
Kiểm toán toàn bộ 200 câu hỏi lý thuyết (Tuần 1-8) và kiểm chứng phép tính bằng NumPy.
Chạy:
  d:\\MachineLearning\\FinalProject\\work\\.venv\\Scripts\\python.exe d:\\MachineLearning\\OnTapLyThuyet200Cau\\verify_questions.py
"""

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

BASE = Path(__file__).resolve().parent


def load_questions():
    js_files = [
        "questions_w1_w2.js",
        "questions_w3_w4.js",
        "questions_w5_w6.js",
        "questions_w7_w8.js",
    ]
    script = (
        "global.window = {}; "
        + " ".join(f"require({json.dumps(str(BASE / f))});" for f in js_files)
        + " process.stdout.write(JSON.stringify(window.ML_QUIZ_BANK));"
    )
    res = subprocess.run(
        ["node", "-e", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(res.stdout)


def verify_structure_and_scope(bank):
    assert len(bank) == 200, f"Tổng số câu phải bằng 200, hiện là {len(bank)}"
    ids = [q["id"] for q in bank]
    assert sorted(ids) == list(range(1, 201)), "ID phải đủ từ 1 đến 200 không trùng!"

    week_counts = Counter(q["week"] for q in bank)
    for w in range(1, 9):
        assert week_counts[w] == 25, f"Tuần {w} phải có đúng 25 câu, hiện có {week_counts[w]}"

    level_counts = Counter(q["level"] for q in bank)
    expected_levels = {"nhan_biet": 60, "thong_hieu": 60, "van_dung_thap": 50, "van_dung_cao": 30}
    assert dict(level_counts) == expected_levels, f"Phân bổ mức độ sai: {dict(level_counts)} != {expected_levels}"

    q_texts = set()
    forbidden_terms = [
        "random forest",
        "decision tree",
        "support vector machine",
        "k-means",
        "kmeans",
        "dbscan",
        "xgboost",
        "lightgbm",
        "catboost",
        "adaboost",
        "transformer",
        "convolutional neural",
        "lstm",
    ]
    bad_dashes = []
    out_of_scope = []

    for q in bank:
        assert isinstance(q["question"], str) and len(q["question"].strip()) >= 15, f"Câu {q['id']} quá ngắn"
        assert q["question"] not in q_texts, f"Trùng nội dung câu hỏi ở ID {q['id']}"
        q_texts.add(q["question"])

        opts = q["options"]
        assert isinstance(opts, list) and len(opts) == 4, f"Câu {q['id']} không đủ 4 đáp án"
        assert all(isinstance(o, str) and len(o.strip()) > 0 for o in opts), f"Câu {q['id']} có đáp án rỗng"
        assert len(set(opts)) == 4, f"Câu {q['id']} có đáp án trùng nhau"
        assert q["answer"] in (0, 1, 2, 3), f"Câu {q['id']} có answer không hợp lệ: {q['answer']}"
        assert isinstance(q["explanation"], str) and len(q["explanation"].strip()) >= 40, f"Giải thích câu {q['id']} quá ngắn"

        blob = " ".join([q["question"], *opts, q["explanation"]])
        if "\u2014" in blob or "\u2013" in blob:
            bad_dashes.append(q["id"])
        low = blob.lower()
        for term in forbidden_terms:
            if term in low:
                out_of_scope.append((q["id"], term))

    ans_dist = Counter(q["answer"] for q in bank)
    print(f"Tổng số câu      : {len(bank)} (Đạt)")
    print(f"Theo tuần (1..8) : {dict(sorted(week_counts.items()))}")
    print(f"Theo mức độ      : {dict(level_counts)}")
    print(f"Phân bổ đáp án   : {dict(sorted(ans_dist.items()))}")
    if bad_dashes:
        print(f"CẢNH BÁO dấu gạch ngang em/en trong câu: {bad_dashes}")
    assert not out_of_scope, f"Phát hiện thuật toán ngoài Tuần 8: {out_of_scope}"
    return {q["id"]: q for q in bank}


def verify_math_answers(by_id):
    def ans_text(qid):
        q = by_id[qid]
        return q["options"][q["answer"]]

    # Tuần 1
    d16 = np.linalg.norm(np.array([4.0, 6.0]) - np.array([1.0, 2.0]))
    assert np.isclose(d16, 5.0) and "5.0" in ans_text(16)

    x_knn = np.array([1.0, 2.0, 10.0])
    y_knn = np.array([10.0, 20.0, 50.0])
    idx17 = np.argsort(np.abs(x_knn - 1.6))[:2]
    assert np.isclose(np.mean(y_knn[idx17]), 15.0) and "15.0" in ans_text(17)

    Xb18 = np.array([[1, 1], [1, 2], [1, 3]], dtype=float)
    w18 = np.linalg.pinv(Xb18.T @ Xb18) @ Xb18.T @ np.array([3.0, 5.0, 7.0])
    assert np.allclose(w18, [1.0, 2.0]) and np.isclose(w18[0] + 4 * w18[1], 9.0) and "9.0" in ans_text(18)

    yt19, yp19 = np.array([2.0, 4.0, 6.0]), np.array([2.0, 2.0, 8.0])
    rss19 = np.sum((yt19 - yp19) ** 2)
    mae19 = np.mean(np.abs(yt19 - yp19))
    r2_19 = 1.0 - rss19 / np.sum((yt19 - yt19.mean()) ** 2)
    assert np.isclose(rss19, 8.0) and np.isclose(mae19, 4 / 3) and np.isclose(r2_19, 0.0)
    assert "RSS = 8" in ans_text(19) and "R² = 0.0" in ans_text(19)

    yt20, yp20 = np.array([10.0, 20.0, 30.0]), np.array([10.0, 22.0, 28.0])
    r2_20 = 1.0 - np.sum((yt20 - yp20) ** 2) / np.sum((yt20 - yt20.mean()) ** 2)
    assert np.isclose(r2_20, 0.96) and "0.96" in ans_text(20)

    r21 = np.corrcoef([1, 2, 3], [5, 3, 1])[0, 1]
    assert np.isclose(r21, -1.0) and "-1.0" in ans_text(21)

    yp22 = np.array([[1, 1, 2], [1, 0, 4]], dtype=float) @ np.array([2.0, 3.0, -1.0])
    assert np.allclose(yp22, [3.0, -2.0]) and "[3.0, -2.0]" in ans_text(22)

    Xb24 = np.array([[1, 0], [1, 2], [1, 4]], dtype=float)
    y24 = np.array([2.0, 2.0, 8.0])
    w24 = np.linalg.pinv(Xb24.T @ Xb24) @ Xb24.T @ y24
    res24 = y24 - Xb24 @ w24
    assert np.allclose(w24, [1.0, 1.5]) and np.isclose(np.sum(res24), 0.0)
    assert "w₀ = 1.0, w₁ = 1.5" in ans_text(24)

    # Tuần 2
    assert np.isclose((2 + 1) / (3 + 2 * 1), 0.6) and "0.60" in ans_text(41)
    assert np.isclose((3 + 1) / (11 + 9 * 1), 0.2) and "0.20" in ans_text(42)
    assert np.isclose((0 + 1) / (5 + 5 * 1), 0.1) and "0.10" in ans_text(43)
    yt44, yp44 = np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0])
    tp = np.sum((yt44 == 1) & (yp44 == 1))
    assert tp == 1 and "0.5" in ans_text(44)
    p45, r45 = 2 / 4, 2 / 2
    f1_45 = 2 * p45 * r45 / (p45 + r45)
    assert np.isclose(f1_45, 2 / 3) and "2/3" in ans_text(45)
    Xg46 = np.array([[2.0, 5.0], [4.0, 5.0]])
    assert np.allclose(Xg46.mean(axis=0), [3.0, 5.0]) and np.allclose(Xg46.var(axis=0), [1.0, 0.0])
    p47 = (0.01 * 0.99) / (0.01 * 0.99 + 0.99 * 0.05)
    assert abs(p47 * 100 - 16.7) < 0.1 and "16.7%" in ans_text(47)
    s48 = 0.75 * (4 / 20) ** 2 * (2 / 20) * (1 / 20)
    assert np.isclose(s48, 0.00015) and "0.00015" in ans_text(48)

    # Tuần 3
    assert np.isclose(np.log(0.8 / 0.2), np.log(4.0)) and "ln(4)" in ans_text(66)
    Xtr67 = np.array([[1.0, 5.0], [3.0, 5.0]])
    mu67 = Xtr67.mean(axis=0)
    sd67 = np.where(Xtr67.std(axis=0) == 0, 1.0, Xtr67.std(axis=0))
    assert np.allclose((np.array([[5.0, 9.0]]) - mu67) / sd67, [[3.0, 4.0]]) and "[3.0, 4.0]" in ans_text(67)
    assert np.isclose(-0.5 * (np.log(0.5) + np.log(0.5)), np.log(2.0)) and "0.6931" in ans_text(68)
    assert np.isclose(0.5 * (1 - 0.5), 0.25) and "0.25" in ans_text(70)
    assert np.isclose(1.0 * 3.0 - 2.0 * 2.0 + 1.0, 0.0) and "z = 0.0" in ans_text(71)

    X72 = np.array([[1.0], [3.0]])
    y72 = np.array([0.0, 1.0])
    p72 = np.array([0.5, 0.5])
    dW72 = (X72.T @ (p72 - y72)) / 2.0
    db72 = np.mean(p72 - y72)
    assert np.isclose(0.0 - 1.0 * dW72[0], 0.5) and np.isclose(db72, 0.0)
    assert "w_mới = 0.5, b_mới = 0.0" in ans_text(72)

    ratio73 = (-np.log(0.01)) / (-np.log(0.9))
    assert abs(ratio73 - 43.7) < 0.1 and "43.7" in ans_text(73)

    # Tuần 4
    cls91, yidx91 = np.unique([7, 1, 5, 1, 3, 2, 6], return_inverse=True)
    assert np.array_equal(cls91, [1, 2, 3, 5, 6, 7]) and np.array_equal(yidx91, [5, 0, 3, 0, 2, 1, 4])
    assert "[5, 0, 3, 0, 2, 1, 4]" in ans_text(91)

    z92 = np.array([2.0, 1.0, 0.0])
    p92 = np.exp(z92 - z92.max())
    p92 = p92 / p92.sum()
    assert abs(p92[0] - 0.665) < 0.001 and "0.665" in ans_text(92)
    assert np.isclose(-np.log(0.5) / 2.0, 0.34657359) and "0.3466" in ans_text(94)
    assert np.allclose(np.array([0.6, 0.3, 0.1]) - np.array([1.0, 0.0, 0.0]), [-0.4, 0.3, 0.1])
    macro96 = (0.5 + 0.8 + 2.0 / 3.0) / 3.0
    assert abs(macro96 - 0.656) < 0.001 and "0.656" in ans_text(96)
    assert np.isclose(2.0 * (-0.4), -0.8) and "dW[0, 0] = -0.8" in ans_text(98)
    assert np.isclose(0.1 * 2.0, 0.2) and "0.2" in ans_text(99)

    # Tuần 5
    X116 = np.array([[-2, -2], [-1, -1], [1, 1], [2, 2]], dtype=float)
    C116 = (X116.T @ X116) / 3.0
    assert np.allclose(C116, np.full((2, 2), 10.0 / 3.0)) and "10/3" in ans_text(116)
    ev117 = np.maximum(np.linalg.eigh(C116)[0][::-1], 0.0)
    assert np.allclose(ev117, [20.0 / 3.0, 0.0]) and "20/3" in ans_text(117)
    assert np.isclose(10.0 ** 2 / (26 - 1), 4.0) and "4.0" in ans_text(118)
    evr119 = np.array([0.50, 0.25, 0.15, 0.10])
    assert int(np.flatnonzero(np.cumsum(evr119) >= 0.80)[0] + 1) == 3 and ans_text(119) == "3"
    assert int(np.flatnonzero(np.cumsum(evr119) >= 0.75)[0] + 1) == 2 and ans_text(122) == "2"

    mu120 = np.array([1.0, 2.0, 3.0])
    W120 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    Z120 = (np.array([2.0, 5.0, 1.0]) - mu120) @ W120.T
    assert np.allclose(Z120, [1.0, -2.0]) and "[1.0, -2.0]" in ans_text(120)
    rec121 = Z120 @ W120 + mu120
    assert np.allclose(rec121, [2.0, 2.0, 1.0]) and "[2.0, 2.0, 1.0]" in ans_text(121)

    # Tuần 6
    X141 = np.array([[0, 2], [2, 4], [10, 0], [12, 2]], dtype=float)
    assert np.allclose(X141[:2].mean(axis=0), [1, 3]) and np.allclose(X141[2:].mean(axis=0), [11, 1])

    X142_0 = np.array([[0, 0], [2, 0]], dtype=float)
    X142_1 = np.array([[10, 2], [10, 4]], dtype=float)
    SW142 = (X142_0 - X142_0.mean(0)).T @ (X142_0 - X142_0.mean(0)) + (X142_1 - X142_1.mean(0)).T @ (X142_1 - X142_1.mean(0))
    assert np.allclose(SW142, [[2, 0], [0, 2]]) and "[[2, 0], [0, 2]]" in ans_text(142)

    mu0_143, mu1_143, mu_143 = np.array([1.0, 0.0]), np.array([5.0, 0.0]), np.array([3.0, 0.0])
    SB143 = 2 * np.outer(mu0_143 - mu_143, mu0_143 - mu_143) + 2 * np.outer(mu1_143 - mu_143, mu1_143 - mu_143)
    assert np.allclose(SB143, [[16, 0], [0, 0]]) and "[[16, 0], [0, 0]]" in ans_text(143)

    Z145 = np.array([[1, 2, 3], [4, 0, -1]], dtype=float) @ np.array([[1, 0], [0, 2], [1, -1]], dtype=float)
    assert np.allclose(Z145, [[4, 1], [3, 1]]) and "[[4, 1], [3, 1]]" in ans_text(145)

    z146 = np.array([0.0, 2.0, 10.0, 12.0])
    j146 = (z146[:2].mean() - z146[2:].mean()) ** 2 / (z146[:2].var(ddof=0) + z146[2:].var(ddof=0))
    assert np.isclose(j146, 50.0) and "50.0" in ans_text(146)

    # Tuần 7
    assert np.allclose(-(2.0 * np.array([0.0, 2.0, 4.0]) - 8.0) / 4.0, [2.0, 1.0, 0.0])
    assert "[2.0, 1.0, 0.0]" in ans_text(169)
    assert 1 + 3 ** 2 + (-4) ** 2 == 26 and "26" in ans_text(173)

    # Tuần 8
    assert 4 * 16 + 16 + 16 * 3 + 3 == 131 and "131" in ans_text(192)
    W1_193 = np.array([[1.0, 1.0], [-1.0, 2.0]])
    X_193 = np.array([[1.0], [-1.0]])
    Z1_193 = W1_193.T @ X_193
    A1_193 = np.maximum(Z1_193, 0.0)
    assert np.allclose(Z1_193, [[2.0], [-1.0]]) and np.allclose(A1_193, [[2.0], [0.0]])
    Z2_194 = np.eye(2) @ A1_193
    p194 = np.exp(Z2_194 - Z2_194.max())
    p194 = p194 / p194.sum()
    assert abs(p194[0, 0] - 0.8808) < 0.001 and abs(-np.log(p194[0, 0]) - 0.1269) < 0.001
    Xc196 = np.array([[5, 0, 1], [1, 1, 4], [0, 6, 0]], dtype=float)
    assert np.array_equal(np.argmax(Xc196, axis=0), [0, 2, 1])
    assert np.isclose((0.0002 - (-0.0002)) / (2e-5), 20.0) and "20.0" in ans_text(198)

    print("Kiểm chứng NumPy cho toàn bộ câu hỏi tính toán: PASS (0 sai lệch)")


def main():
    bank = load_questions()
    by_id = verify_structure_and_scope(bank)
    verify_math_answers(by_id)
    print("TẤT CẢ KIỂM TRA 200 CÂU HỎI ĐỀU ĐẠT!")


if __name__ == "__main__":
    main()
