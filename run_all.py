# -*- coding: utf-8 -*-
"""
run_all.py — 전체 파이프라인 오케스트레이터

  [단계 0] check_env.py          환경/데이터 검증 (FAIL 시 즉시 중단)
  [단계 1] train_stage1_lgbm.py  1차 학습: LightGBM 빠른 검증 (CPU, 20~40분)
  [단계 2] train_and_pack.py     2차 학습: RoBERTa-large + 제출 zip 생성 (GPU, 4~6시간)

실행:
  python run_all.py                # 전체 실행
  python run_all.py --skip-stage1  # 1차 건너뛰고 2차만
  python run_all.py --fast-stage1  # 1차를 FAST 모드(2~4분 동작확인)로

각 단계는 독립 프로세스로 실행되어, 실패 시 어느 단계에서 왜 실패했는지
명확히 표시하고 중단합니다.
"""
import os
import subprocess
import sys
import time

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def run_stage(title, script, env_extra=None, timeout=None):
    print("\n" + "=" * 66)
    print(f" {title}")
    print("=" * 66, flush=True)
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    t0 = time.time()
    # 자식 출력을 실시간으로 그대로 흘려보냄 (긴 학습 로그 확인용)
    r = subprocess.run([sys.executable, "-u", script], env=env, timeout=timeout)
    dt = (time.time() - t0) / 60
    if r.returncode != 0:
        print(f"\n!! [{title}] 실패 (exit={r.returncode}, {dt:.1f}분). "
              f"위 로그의 오류를 해결한 뒤 다시 실행하세요.")
        sys.exit(r.returncode)
    print(f"\n[{title}] 완료 ({dt:.1f}분)")


def main():
    args = set(sys.argv[1:])
    skip1 = "--skip-stage1" in args
    fast1 = "--fast-stage1" in args
    t0 = time.time()

    run_stage("단계 0/2 — 환경/데이터 검증", "check_env.py")

    if skip1:
        print("\n(--skip-stage1: 1차 학습 건너뜀)")
    else:
        run_stage("단계 1/2 — 1차 학습 (LightGBM 빠른 검증)",
                  "train_stage1_lgbm.py",
                  env_extra={"STAGE1_FAST": "1"} if fast1 else None)

    run_stage("단계 2/2 — 2차 학습 (RoBERTa-large) + 제출 zip",
              "train_and_pack.py")

    print("\n" + "=" * 66)
    print(f" 전체 완료!  총 소요 {(time.time()-t0)/60:.0f}분")
    print(" 제출 파일: ./submit_v3.zip  (이 파일을 대회 페이지에 제출)")
    print("=" * 66)


if __name__ == "__main__":
    main()
