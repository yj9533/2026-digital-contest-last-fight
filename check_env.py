# -*- coding: utf-8 -*-
"""
check_env.py — [단계 0] 환경/데이터 검증
학습 시작 전에 버전·GPU·데이터 무결성을 전부 점검한다.
하나라도 FAIL이면 원인을 출력하고 종료 코드 1을 반환한다.

  python check_env.py
"""
import json
import os
import sys

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

DATA_DIR = "./data"
RESULTS = []  # (level, name, detail)


def ok(name, detail=""):
    RESULTS.append(("OK", name, detail))
    print(f"  [OK]   {name}  {detail}")


def warn(name, detail=""):
    RESULTS.append(("WARN", name, detail))
    print(f"  [WARN] {name}  {detail}")


def fail(name, detail=""):
    RESULTS.append(("FAIL", name, detail))
    print(f"  [FAIL] {name}  {detail}")


def check_python():
    print("\n--- Python ---")
    v = sys.version_info
    if (v.major, v.minor) == (3, 11):
        ok("Python 3.11", sys.version.split()[0])
    else:
        warn(f"Python {v.major}.{v.minor}",
             "평가 서버 권장은 3.11입니다. install_env.ps1로 .venv311을 만들어 사용하세요.")


def check_torch():
    print("\n--- PyTorch / GPU ---")
    try:
        import torch
    except ImportError:
        fail("torch 미설치", "install_env.ps1을 먼저 실행하세요.")
        return
    ver = torch.__version__
    if ver.startswith("2.7"):
        ok(f"torch {ver}")
    else:
        warn(f"torch {ver}", "서버는 2.7.1+cu128 — 가급적 맞추세요.")
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
        ok(f"GPU: {name}", f"capability={cap} VRAM={vram:.1f}GB")
        if cap[0] >= 12 and not ver.startswith("2.7"):
            warn("Blackwell(sm_120) GPU", "torch 2.7 미만은 이 GPU를 지원하지 않습니다.")
        if vram < 14:
            warn("VRAM<14GB", "train_and_pack.py의 BATCH_SIZE=8, GRAD_ACCUM=4 권장")
    else:
        if os.environ.get("SKIP_GPU") == "1":
            warn("GPU 미감지", "SKIP_GPU=1 — GPU 없이 진행 (2차 학습은 비현실적으로 느림)")
        else:
            fail("GPU 미감지", "cu128용 torch가 맞게 설치됐는지 확인. "
                 "(pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128)")


def check_transformers():
    print("\n--- transformers ---")
    try:
        import transformers
    except ImportError:
        fail("transformers 미설치", "pip install transformers==4.46.3")
        return
    v = transformers.__version__
    if v == "4.46.3":
        ok("transformers 4.46.3 (서버와 동일)")
    else:
        warn(f"transformers {v}", "서버는 4.46.3 — pip install transformers==4.46.3 권장")


def check_others():
    print("\n--- 기타 패키지 ---")
    for mod in ("numpy", "sklearn", "lightgbm"):
        try:
            m = __import__(mod)
            ok(mod, getattr(m, "__version__", ""))
        except ImportError:
            fail(f"{mod} 미설치", "pip install -r requirements_local.txt")


def check_data():
    print("\n--- 데이터 ---")
    req = {
        "train.jsonl": True, "train_labels.csv": True,
        "test.jsonl": False, "sample_submission.csv": False,
    }
    for fn, hard in req.items():
        p = os.path.join(DATA_DIR, fn)
        if os.path.exists(p):
            ok(fn, f"{os.path.getsize(p)/1024/1024:.1f}MB")
        else:
            (fail if hard else warn)(f"{fn} 없음", f"경로: {p}")

    tp = os.path.join(DATA_DIR, "train.jsonl")
    lp = os.path.join(DATA_DIR, "train_labels.csv")
    if os.path.exists(tp):
        try:
            with open(tp, encoding="utf-8") as f:
                first = json.loads(f.readline())
            missing = [k for k in ("id", "session_meta", "history", "current_prompt")
                       if k not in first]
            if missing:
                fail("train.jsonl 스키마", f"누락 키: {missing}")
            else:
                ok("train.jsonl 스키마 (4개 키 확인)")
            n = sum(1 for _ in open(tp, encoding="utf-8"))
            ok("train.jsonl 행 수", f"{n:,}")
        except Exception as e:
            fail("train.jsonl 파싱", str(e))
    if os.path.exists(lp):
        with open(lp, encoding="utf-8") as f:
            header = f.readline().strip().split(",")
        if header[:2] == ["id", "action"]:
            ok("train_labels.csv 헤더 (id,action)")
        else:
            fail("train_labels.csv 헤더", str(header))


def check_disk():
    print("\n--- 디스크 ---")
    try:
        import shutil
        free = shutil.disk_usage(".").free / 1024**3
        if free < 10:
            warn(f"여유 공간 {free:.0f}GB", "모델/제출물에 최소 5~10GB 권장")
        else:
            ok(f"여유 공간 {free:.0f}GB")
    except Exception:
        pass


def main():
    print("=" * 62)
    print(" 환경 검증 (check_env.py)")
    print("=" * 62)
    check_python()
    check_torch()
    check_transformers()
    check_others()
    check_data()
    check_disk()

    n_fail = sum(1 for lv, _, _ in RESULTS if lv == "FAIL")
    n_warn = sum(1 for lv, _, _ in RESULTS if lv == "WARN")
    print("\n" + "=" * 62)
    print(f" 결과: OK={len(RESULTS)-n_fail-n_warn}  WARN={n_warn}  FAIL={n_fail}")
    if n_fail:
        print(" FAIL 항목을 해결한 뒤 다시 실행하세요.")
        sys.exit(1)
    print(" 환경 검증 통과 — 다음 단계 진행 가능")
    print("=" * 62)


if __name__ == "__main__":
    main()
