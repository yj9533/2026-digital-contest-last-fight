# ============================================================================
# install_env.ps1 — 개발 환경 구성 (Windows PowerShell)
#   Python 3.11 가상환경 생성 + 평가 서버와 버전을 맞춘 패키지 설치
#   (평가 서버: Python 3.11 / torch 2.7.1+cu128 / transformers 4.46.3)
#
# 사용법: 프로젝트 폴더에서
#   PowerShell을 열고  ->  .\install_env.ps1
#   (실행 정책 오류 시: PowerShell을 관리자로 열어
#    Set-ExecutionPolicy -Scope CurrentUser RemoteSigned  실행 후 재시도)
# ============================================================================

$ErrorActionPreference = "Stop"

Write-Host "=== [1/5] Python 3.11 확인 ===" -ForegroundColor Cyan
try {
    $pyver = & py -3.11 --version 2>&1
    Write-Host " 발견: $pyver"
} catch {
    Write-Host " Python 3.11이 설치되어 있지 않습니다." -ForegroundColor Red
    Write-Host " https://www.python.org/downloads/release/python-3119/ 에서"
    Write-Host " 'Windows installer (64-bit)'를 설치한 뒤 (Add to PATH 체크) 다시 실행하세요."
    exit 1
}

Write-Host "=== [2/5] 가상환경 생성 (.venv311) ===" -ForegroundColor Cyan
if (-not (Test-Path ".venv311")) {
    & py -3.11 -m venv .venv311
    Write-Host " 생성 완료"
} else {
    Write-Host " 이미 존재 — 재사용"
}

Write-Host "=== [3/5] 가상환경 활성화 + pip 업그레이드 ===" -ForegroundColor Cyan
& .\.venv311\Scripts\Activate.ps1
python -m pip install --upgrade pip

Write-Host "=== [4/5] PyTorch 2.7.1 (CUDA 12.8, 5070 Ti/Blackwell 지원) 설치 ===" -ForegroundColor Cyan
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128

Write-Host "=== [5/5] 나머지 패키지 설치 (평가 서버 버전 고정) ===" -ForegroundColor Cyan
pip install -r requirements_local.txt

Write-Host ""
Write-Host "=== 설치 완료. 환경 검증을 실행합니다 ===" -ForegroundColor Green
python check_env.py

Write-Host ""
Write-Host "다음 단계:" -ForegroundColor Yellow
Write-Host "  python run_all.py        (전체: 환경검증 -> 1차 LGBM -> 2차 RoBERTa -> 제출zip)"
Write-Host "  ※ 새 터미널을 열 때마다:  .\.venv311\Scripts\Activate.ps1  로 가상환경 활성화"
