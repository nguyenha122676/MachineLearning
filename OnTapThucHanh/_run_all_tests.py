"""
Chạy chấm điểm toàn bộ 8 ngày (thang 100 điểm mỗi ngày, tổng 800 điểm).
- Mặc định: chấm các file bai_tap_thuc_hanh.py
- Truyền đối số `dap_an`: chấm các file dap_an_tham_khao.py
"""

import importlib.util
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

BASE_DIR = Path(__file__).resolve().parent


def _load_module(path: Path, unique_name: str):
    spec = importlib.util.spec_from_file_location(unique_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Không nạp được module từ {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    mode = "dap_an" if (len(sys.argv) > 1 and sys.argv[1].lower() in {"dap_an", "dapan", "answer", "ref"}) else "bai_tap"
    filename = "dap_an_tham_khao.py" if mode == "dap_an" else "bai_tap_thuc_hanh.py"
    label_mode = "ĐÁP ÁN THAM KHẢO" if mode == "dap_an" else "BÀI TẬP THỰC HÀNH"

    print("#" * 72)
    print(f" CHẤM TỔNG HỢP 8 NGÀY ({label_mode}) — THANG 100 ĐIỂM/NGÀY")
    print("#" * 72)

    day_dirs = sorted(p for p in BASE_DIR.iterdir() if p.is_dir() and p.name.startswith("Ngay"))
    results = []
    orig_path = sys.path[:]

    for d in day_dirs:
        target = d / filename
        dir_str = str(d)
        base_str = str(BASE_DIR)
        sys.modules.pop("bai_tap_thuc_hanh", None)
        sys.path[:] = [dir_str, base_str] + [p for p in orig_path if p not in (dir_str, base_str)]

        mod = _load_module(target, f"runner_{d.name}_{mode}")
        print()
        score, total = mod.run_tests(mod)
        results.append((d.name, int(score), int(total)))

    sys.path[:] = orig_path

    print("\n" + "#" * 72)
    print(" BẢNG TỔNG KẾT ĐIỂM 8 NGÀY")
    print("#" * 72)
    sum_score = 0
    sum_total = 0
    for name, sc, tot in results:
        sum_score += sc
        sum_total += tot
        mark = "PASS" if sc == tot else ("CHƯA XONG" if sc == 0 else "MỘT PHẦN")
        print(f"  {name:<36} : {sc:>3} / {tot:<3} ({mark})")
    print("-" * 72)
    print(f"  TỔNG CỘNG 8 NGÀY                     : {sum_score:>3} / {sum_total:<3} điểm")
    print("#" * 72)
    sys.exit(0 if sum_score == sum_total else 1)


if __name__ == "__main__":
    main()
