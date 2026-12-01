"""
Tiện ích chấm điểm tự động thang 100 cho bộ bài tập OnTapThucHanh.
Chỉ sử dụng thư viện chuẩn Python và NumPy.
"""

import sys
import traceback
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


class TestMismatchError(AssertionError):
    """Ngoại lệ mang theo Program output, Expected output và gợi ý debug."""

    def __init__(self, case_name: str, actual: str, expected: str, hint: str = ""):
        self.case_name = case_name
        self.actual = actual
        self.expected = expected
        self.hint = hint
        super().__init__(f"{case_name} | Program: {actual} | Expected: {expected}")


def format_value(val, max_chars: int = 240) -> str:
    """Định dạng giá trị (ndarray, dict, tuple, list, scalar) gọn và dễ đọc."""
    if isinstance(val, np.ndarray):
        body = np.array2string(
            val,
            precision=5,
            suppress_small=True,
            threshold=30,
            max_line_width=100,
        )
        body = " ".join(body.split()) if val.ndim <= 1 else body.replace("\n", "\n                 ")
        out = f"ndarray(shape={val.shape}, dtype={val.dtype}) {body}"
    elif isinstance(val, dict):
        parts = [f"{k!r}: {format_value(v, max_chars=80)}" for k, v in val.items()]
        out = "{" + ", ".join(parts) + "}"
    elif isinstance(val, (tuple, list)):
        lbr, rbr = ("(", ")") if isinstance(val, tuple) else ("[", "]")
        parts = [format_value(v, max_chars=80) for v in val[:8]]
        if len(val) > 8:
            parts.append(f"... (+{len(val) - 8} mục)")
        out = lbr + ", ".join(parts) + rbr
    elif isinstance(val, (float, np.floating)):
        fval = float(val)
        out = repr(fval) if not np.isfinite(fval) else f"{fval:.6g}"
    else:
        out = repr(val)

    if len(out) > max_chars:
        return out[: max_chars - 3] + "..."
    return out


def check_array(
    actual,
    expected,
    case_name: str,
    rtol: float = 1e-5,
    atol: float = 1e-6,
    check_dtype=None,
    hint: str = "",
):
    """Kiểm tra mảng số thực/nguyên về shape, dtype (nếu có) và sai số np.allclose."""
    exp_arr = np.asarray(expected)
    if actual is None:
        raise TestMismatchError(
            case_name,
            "None (hàm chưa return giá trị)",
            format_value(exp_arr),
            hint=hint,
        )
    try:
        act_arr = np.asarray(actual)
    except Exception as exc:
        raise TestMismatchError(
            case_name,
            f"Không chuyển được sang ndarray: {format_value(actual)} ({exc})",
            format_value(exp_arr),
            hint=hint,
        ) from exc

    if act_arr.shape != exp_arr.shape:
        raise TestMismatchError(
            f"{case_name} (sai shape)",
            f"shape={act_arr.shape}, value={format_value(act_arr)}",
            f"shape={exp_arr.shape}, value={format_value(exp_arr)}",
            hint=hint,
        )

    if check_dtype is not None:
        req_dt = np.dtype(check_dtype)
        if act_arr.dtype != req_dt:
            raise TestMismatchError(
                f"{case_name} (sai dtype)",
                f"dtype={act_arr.dtype}, value={format_value(act_arr)}",
                f"dtype={req_dt}, value={format_value(exp_arr)}",
                hint=hint,
            )

    try:
        act_f = act_arr.astype(np.float64)
        exp_f = exp_arr.astype(np.float64)
    except Exception as exc:
        raise TestMismatchError(
            case_name,
            f"Không phải mảng số hợp lệ: {format_value(act_arr)} ({exc})",
            format_value(exp_arr),
            hint=hint,
        ) from exc

    if not np.allclose(act_f, exp_f, rtol=rtol, atol=atol, equal_nan=False):
        if act_f.size > 0 and np.all(np.isfinite(act_f)) and np.all(np.isfinite(exp_f)):
            diff_info = f" (max_diff={float(np.max(np.abs(act_f - exp_f))):.3e})"
        else:
            diff_info = " (chứa NaN/Inf hoặc sai giá trị)"
        raise TestMismatchError(
            case_name,
            f"{format_value(act_arr)}{diff_info}",
            format_value(exp_arr),
            hint=hint,
        )


def check_equal(actual, expected, case_name: str, check_dtype=None, hint: str = ""):
    """Kiểm tra bằng nhau tuyệt đối (dùng cho nhãn chuỗi, mảng int hoặc giá trị rời rạc)."""
    if isinstance(expected, (np.ndarray, list, tuple)):
        exp_arr = np.asarray(expected)
        if actual is None:
            raise TestMismatchError(
                case_name,
                "None (hàm chưa return giá trị)",
                format_value(exp_arr),
                hint=hint,
            )
        act_arr = np.asarray(actual)
        if act_arr.shape != exp_arr.shape:
            raise TestMismatchError(
                f"{case_name} (sai shape)",
                f"shape={act_arr.shape}, value={format_value(act_arr)}",
                f"shape={exp_arr.shape}, value={format_value(exp_arr)}",
                hint=hint,
            )
        if check_dtype is not None and act_arr.dtype != np.dtype(check_dtype):
            raise TestMismatchError(
                f"{case_name} (sai dtype)",
                f"dtype={act_arr.dtype}, value={format_value(act_arr)}",
                f"dtype={np.dtype(check_dtype)}, value={format_value(exp_arr)}",
                hint=hint,
            )
        if not np.array_equal(act_arr, exp_arr):
            raise TestMismatchError(
                case_name,
                format_value(act_arr),
                format_value(exp_arr),
                hint=hint,
            )
        return

    if check_dtype is not None:
        if check_dtype is int and isinstance(actual, bool):
            raise TestMismatchError(
                f"{case_name} (sai kiểu)",
                f"bool ({actual!r})",
                f"int ({expected!r})",
                hint=hint,
            )
        if not isinstance(actual, check_dtype):
            raise TestMismatchError(
                f"{case_name} (sai kiểu)",
                f"{type(actual).__name__} ({format_value(actual)})",
                f"{check_dtype.__name__} ({format_value(expected)})",
                hint=hint,
            )

    if actual != expected:
        raise TestMismatchError(
            case_name,
            format_value(actual),
            format_value(expected),
            hint=hint,
        )


def check_scalar(actual, expected, case_name: str, tol: float = 1e-6, check_type=None, hint: str = ""):
    """Kiểm tra một số vô hướng (int/float/bool) kèm sai số cho phép."""
    if check_type is not None:
        if check_type is int and isinstance(actual, bool):
            raise TestMismatchError(
                f"{case_name} (sai kiểu)",
                f"bool ({actual!r})",
                f"int ({expected!r})",
                hint=hint,
            )
        if not isinstance(actual, check_type):
            raise TestMismatchError(
                f"{case_name} (sai kiểu)",
                f"{type(actual).__name__} ({format_value(actual)})",
                f"{check_type.__name__} ({format_value(expected)})",
                hint=hint,
            )

    if isinstance(expected, bool):
        if actual is not expected:
            raise TestMismatchError(case_name, repr(actual), repr(expected), hint=hint)
        return

    try:
        act_f = float(actual)
        exp_f = float(expected)
    except Exception as exc:
        raise TestMismatchError(
            case_name,
            f"{type(actual).__name__} ({format_value(actual)})",
            format_value(expected),
            hint=hint,
        ) from exc

    if not np.isfinite(act_f) or abs(act_f - exp_f) > tol:
        raise TestMismatchError(
            case_name,
            format_value(act_f),
            f"{format_value(exp_f)} (sai số <= {tol:.1e})",
            hint=hint,
        )


def check_dict_keys(d, keys, case_name: str, hint: str = ""):
    """Kiểm tra đầu ra là dict và chứa đủ các khóa yêu cầu."""
    if not isinstance(d, dict):
        raise TestMismatchError(
            case_name,
            f"type={type(d).__name__}, value={format_value(d)}",
            f"dict có keys {list(keys)}",
            hint=hint,
        )
    missing = [k for k in keys if k not in d]
    if missing:
        raise TestMismatchError(
            case_name,
            f"dict thiếu key {missing} (hiện có: {sorted(d.keys())})",
            f"dict đủ keys {list(keys)}",
            hint=hint,
        )


def check_condition(cond: bool, case_name: str, actual_desc: str, expected_desc: str, hint: str = ""):
    """Kiểm tra điều kiện bất đẳng thức/ngưỡng, luôn báo rõ cả Program và Expected."""
    if not bool(cond):
        raise TestMismatchError(case_name, actual_desc, expected_desc, hint=hint)


def check_raises(fn, args, kwargs, exc_type, case_name: str, hint: str = ""):
    """Kiểm tra hàm phải ném đúng loại ngoại lệ exc_type (vẫn giữ NotImplementedError cho chưa làm)."""
    try:
        res = fn(*args, **(kwargs or {}))
    except NotImplementedError:
        if exc_type is NotImplementedError:
            return
        raise
    except Exception as exc:
        if isinstance(exc, exc_type):
            return
        raise TestMismatchError(
            case_name,
            f"ném nhầm lỗi {type(exc).__name__}: {exc}",
            f"raise {exc_type.__name__}",
            hint=hint,
        ) from exc
    raise TestMismatchError(
        case_name,
        f"trả về {format_value(res)} (không báo lỗi)",
        f"raise {exc_type.__name__}",
        hint=hint,
    )


def run_test_suite(title: str, items: list) -> tuple:
    """
    Chạy độc lập từng bài test trong `items` [(label, max_pts, fn), ...].
    Tổng max_pts phải bằng 100. Trả về (score, 100).
    """
    total_pts = sum(int(pts) for _, pts, _ in items)
    if total_pts != 100:
        raise ValueError(f"Tổng điểm suite phải bằng 100, hiện là {total_pts}")

    print("=" * 72)
    print(f" {title}")
    print("=" * 72)

    score = 0
    for label, max_pts, test_fn in items:
        try:
            note = test_fn()
            score += int(max_pts)
            extra = f" | {note}" if note else ""
            print(f"[PASS]     {label:<40} (+{max_pts}/{max_pts} điểm{extra})")
        except NotImplementedError as exc:
            print(f"[CHƯA LÀM] {label:<40} (0/{max_pts} điểm) -> {exc}")
        except TestMismatchError as exc:
            print(f"[FAIL]     {label:<40} (0/{max_pts} điểm)")
            print(f"  Case           : {exc.case_name}")
            print(f"  Program output : {exc.actual}")
            print(f"  Expected output: {exc.expected}")
            if exc.hint:
                print(f"  Gợi ý          : {exc.hint}")
        except Exception as exc:
            frames = traceback.extract_tb(exc.__traceback__)
            user_frames = [f for f in frames if not f.filename.endswith("_test_utils.py")]
            last_f = user_frames[-1] if user_frames else (frames[-1] if frames else None)
            loc = f"{last_f.filename.split('/')[-1].split(chr(92))[-1]}:{last_f.lineno} ({last_f.name})" if last_f else "unknown"
            print(f"[ERROR]    {label:<40} (0/{max_pts} điểm)")
            print(f"  Lỗi runtime    : {type(exc).__name__}: {exc}")
            print(f"  Tại dòng       : {loc}")

    print("-" * 72)
    print(f" TỔNG ĐIỂM: {score} / 100 điểm")
    print("=" * 72)
    return score, 100
