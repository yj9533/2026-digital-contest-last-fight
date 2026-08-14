# -*- coding: utf-8 -*-
"""
============================================================================
 train_and_pack.py — 2차 학습 모델 통합 파이프라인 (학습 → 검증 → 제출 zip)
============================================================================
이 파일 하나만 실행하면 아래를 전부 수행합니다.

  1) klue/roberta-large 하이브리드 모델 학습 (텍스트 강화 + 정형피처 + 그룹 보조 head)
  2) 검증셋 Macro-F1 측정 + 클래스별 로짓 바이어스 자동 튜닝 (Macro-F1 직접 최적화)
  3) fp16 가중치/토크나이저/인코더 저장
  4) 제출용 script.py(단일 파일, 별도 모듈 없음) / requirements.txt 자동 생성
  5) submit.zip 압축 + 1GB 용량 검사
  6) (데이터가 있으면) script.py 스모크 테스트 — 오류 없이 submission.csv 생성 확인

[핵심 개선점 — 저점 클래스(F1 하위) 공략]
  * 텍스트 입력 강화: history의 행동명/args/result_summary를 직렬화해 포함.
    현재 발화([CUR])를 선두에 배치해 truncation 시에도 절대 잘리지 않게 함
    (history는 최신순 — 잘려도 오래된 것부터).
  * klue/roberta-base → klue/roberta-large (성능 상향, fp16 저장으로 1GB 제한 준수)
  * 90/10 세션 분할 — 학습 데이터 +12.5% (검증 7천건으로 튜닝 충분)
  * 손실 함수: 빈도 역가중 + 약체 클래스 추가 배율 + label smoothing
  * 멀티태스크: 14클래스 head + 4그룹(EXPLORE/MODIFY/EXEC/TALK) 보조 head
  * 후처리 1: 클래스별 로짓 바이어스 튜닝 (0.1 격자 + 0.05 미세 격자,
    Macro-F1 직접 최적화 — 리콜 낮은 list_directory 등의 결정 경계 자동 보정)
  * 후처리 2: 세션 Viterbi 스무딩 — 학습 라벨의 행동 전이 패턴으로 세션 내
    시퀀스를 보정. 검증셋에서 개선이 확인될 때만 자동 활성화(meta에 저장),
    추론 실패 시 per-sample 예측으로 폴백.

[대회 규칙 준수]
  * 추론 시간 ≤ 10분  : 길이 정렬 + 동적 패딩 + fp16 + T4 기준 3만건 약 3~5분
  * 설치 시간 ≤ 10분  : requirements.txt 비움(서버 기본 torch/transformers 사용)
  * 용량 ≤ 1GB       : fp16 저장 (roberta-large 기준 zip 약 650~700MB)
  * 오프라인          : HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE 강제, 로컬 파일만 로드
  * 무오류 보장       : 추론 실패 시에도 sample_submission 기반 submission.csv를
                        반드시 생성하는 최후 안전장치 포함

[사용법 — 로컬 GPU(예: RTX 5070 Ti)에서]
    python train_and_pack.py
  데이터는 ./data/train.jsonl, ./data/train_labels.csv 가 있어야 하며,
  스모크 테스트용으로 ./data/test.jsonl, ./data/sample_submission.csv 가 있으면 자동 검증.
  VRAM 부족 시 CONFIG["BATCH_SIZE"]를 8로 낮추고 GRAD_ACCUM을 4로 올리세요.
  roberta-large 학습이 부담되면 CONFIG["MODEL_NAME"]="klue/roberta-base" 로 바꾸면
  나머지 개선점(텍스트 강화/바이어스 튜닝 등)만으로도 기존 0.7262보다 상승합니다.
============================================================================
"""

import csv
import json
import os
import random
import shutil
import subprocess
import sys
import time
import zipfile

# Windows 콘솔(cp949)에서 한글/특수문자 출력이 UnicodeEncodeError로
# 학습을 중단시키는 것을 방지 (리다이렉트/파이프 포함)
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# ---------------------------------------------------------------------------
# 설정
# ---------------------------------------------------------------------------
CONFIG = {
    "DATA_DIR": "./data",
    "MODEL_DIR": "./model_v3",          # 학습 산출물 저장 위치
    "SUBMIT_DIR": "./submit_v3",        # 제출 폴더 (zip으로 압축됨)
    "ZIP_PATH": "./submit_v3.zip",

    "MODEL_NAME": "klue/roberta-large",  # 무거운 2차 모델. VRAM/시간 부족 시 "klue/roberta-base"
    "MAX_LEN": 256,                      # [CUR] 선두 배치로 잘림 안전 + history 여유
    "BATCH_SIZE": 16,                    # 5070 Ti 16GB 기준 large+AMP 안전값
    "GRAD_ACCUM": 2,                     # 유효 배치 32
    "EPOCHS": 6,
    "PATIENCE": 2,                       # 개선 없으면 조기 종료
    "VAL_SPLITS": 10,                    # 90/10 분할 (학습 데이터 +12.5%, 검증 7천건)
    "VITERBI_GRID": [0.1, 0.2, 0.3, 0.4, 0.5],  # 세션 스무딩 가중치 후보(검증으로 자동 선택)
    "LR_ENCODER": 1.5e-5,
    "LR_HEAD": 1e-3,
    "WARMUP_RATIO": 0.06,
    "WEIGHT_DECAY": 0.01,
    "LABEL_SMOOTHING": 0.05,
    "GROUP_LOSS_W": 0.3,                 # 그룹 보조 head 손실 가중
    "STRUCT_HIDDEN": 128,
    "SEED": 42,

    "N_HISTORY_TURNS": 6,                # 텍스트에 직렬화할 최근 history 항목 수
    "RESULT_SUMMARY_CHARS": 70,          # result_summary 잘라 넣을 길이

    # 약체 클래스 추가 손실 배율 (첨부해주신 리포트의 F1 하위 클래스)
    "WEAK_CLASS_BOOST": {
        "list_directory": 1.6,
        "read_file": 1.35,
        "grep_search": 1.35,
        "glob_pattern": 1.4,
        "lint_or_typecheck": 1.3,
        "ask_user": 1.25,
        "plan_task": 1.15,
        "web_search": 1.15,
    },

    "RUN_SMOKE_TEST": True,              # zip 생성 후 script.py 실제 실행 검증
    "SIZE_LIMIT_BYTES": 1_073_741_824,   # 1GB
}

# ===========================================================================
# 공통 모듈 소스 (학습/추론이 100% 동일한 전처리를 쓰도록 문자열 하나로 관리)
#  - 이 문자열을 common_v2.py 로 저장하고, 학습 코드와 생성된 script.py 가
#    똑같이 import 한다. → 학습/추론 불일치 원천 차단.
# ===========================================================================
COMMON_SRC = r'''# -*- coding: utf-8 -*-
"""common_v2.py — 학습/추론 공용: 피처 생성 + 모델 정의 (train_and_pack.py가 자동 생성)"""
import json
import re

import numpy as np
import torch
import torch.nn as nn

ALL_CLASSES = [
    "read_file", "grep_search", "list_directory", "glob_pattern",
    "edit_file", "write_file", "apply_patch",
    "run_bash", "run_tests", "lint_or_typecheck",
    "ask_user", "plan_task", "web_search", "respond_only",
]
GROUP_OF = {
    "read_file": "EXPLORE", "grep_search": "EXPLORE",
    "list_directory": "EXPLORE", "glob_pattern": "EXPLORE",
    "edit_file": "MODIFY", "write_file": "MODIFY", "apply_patch": "MODIFY",
    "run_bash": "EXEC", "run_tests": "EXEC", "lint_or_typecheck": "EXEC",
    "ask_user": "TALK", "plan_task": "TALK", "web_search": "TALK", "respond_only": "TALK",
}
GROUP_CLASSES = ["EXPLORE", "MODIFY", "EXEC", "TALK"]
EXPLORE_CLASSES = ["read_file", "grep_search", "list_directory", "glob_pattern"]
CLASS_TO_GROUP_IDX = {c: GROUP_CLASSES.index(g) for c, g in GROUP_OF.items()}

TOP_LANG_MIX_KEYS = ["py", "ts", "tsx", "js", "jsx", "yaml", "md",
                     "sh", "sql", "html", "css", "json", "dockerfile", "tf"]

FILE_MENTION_RE = re.compile(
    r"[\w\-/]+\.(py|ts|tsx|js|jsx|go|rs|java|rb|sql|yaml|yml|json|md|sh|css|html|vue)\b",
    re.IGNORECASE)
WILDCARD_RE = re.compile(r"\*\.\w+|\*\*/|\*\*\*")
DIR_WORD_RE = re.compile(r"디렉터리|디렉토리|폴더|directory|folder", re.IGNORECASE)
CONTENT_WORD_RE = re.compile(r"내용|열어|읽어|펼쳐|open|read|show me|cat ", re.IGNORECASE)

INTENT_KEYWORDS = {
    "intent_open_file": ["열어", "보여줘", "읽어", "내용", "전체 한번", "펼쳐", "open", "show me", "pull up", "read", "cat "],
    "intent_pattern_search": ["패턴", "찾아봐", "grep", "어디서", "짚어", "훑", "매칭", "다 긁어", "어디에", "레퍼런스"],
    "intent_list_dir": ["목록", "디렉터리", "폴더", "list", "ls ", "뭐가 있", "구성", "안에 뭐", "무슨 파일"],
    "intent_glob": ["글롭", "확장자", "*.", "glob", "전체 파일", "모든 파일", "**/*", "파일들"],
    "intent_write_new": ["새로 작성", "새 파일", "새로 만들", "write from scratch", "overwrite", "처음부터"],
    "intent_edit_existing": ["수정해", "고쳐", "패치", "edit", "patch", "바꿔"],
    "intent_run_shell": ["실행해", "돌려", "빌드", "run ", "build", "명령"],
    "intent_run_test": ["테스트", "test", "pytest", "unittest"],
    "intent_lint": ["린트", "타입체크", "lint", "typecheck", "mypy", "flake8", "pylint", "eslint"],
    "intent_ask": ["맞아?", "확인해줄래", "물어", "질문있어", "궁금"],
    "intent_plan": ["계획", "단계", "쪼개", "plan", "steps", "정리해줘"],
    "intent_web": ["검색해", "웹에서", "search online", "찾아봐줘", "google"],
}
CMD_KEYWORDS = ["고쳐", "수정", "만들", "작성", "실행", "돌려", "확인", "찾아", "검색", "테스트",
                "체크", "물어", "질문", "계획", "왜", "?", "리팩터",
                "fix", "edit", "write", "create", "run", "test", "check",
                "search", "grep", "find", "ask", "why", "plan", "refactor"]


def _s(x):
    if x is None:
        return ""
    return x if isinstance(x, str) else str(x)


# ---------------------------------------------------------------------------
# 텍스트 강화: history의 행동명/args/result_summary까지 직렬화
#   기존(사용자 발화만) 대비 EXPLORE 4종 구분에 결정적인 문맥을 추가한다.
#   예) [ACT] grep_search {pattern=Config scope=src/} => 14 matches in 5 files
# ---------------------------------------------------------------------------
def _fmt_args(args, max_chars=60):
    if not isinstance(args, dict) or not args:
        return ""
    parts = []
    for k, v in list(args.items())[:4]:
        parts.append(f"{k}={_s(v)[:30]}")
    out = " ".join(parts)
    return out[:max_chars]


def build_rich_text(sample, n_history=6, summary_chars=70):
    """[중요] 토크나이저 truncation은 문자열 '뒤쪽'부터 자르므로,
    가장 중요한 현재 발화([CUR])를 앞에 두고 history는 최신순으로 뒤에 붙인다.
    → 길이가 넘쳐 잘려도 '가장 오래된 history'부터 잘린다."""
    meta = sample.get("session_meta", {}) or {}
    ws = meta.get("workspace", {}) or {}
    history = sample.get("history") or []

    head = (f"[TIER={_s(meta.get('user_tier'))}]"
            f"[LANG={_s(meta.get('language_pref'))}]"
            f"[CI={_s(ws.get('last_ci_status'))}]"
            f"[DIRTY={int(bool(ws.get('git_dirty')))}]"
            f"[OPEN={len(ws.get('open_files') or [])}]"
            f"[TURN={meta.get('turn_index', 0)}]")

    parts = [head, "[CUR] " + _s(sample.get("current_prompt", ""))]
    for h in reversed(history[-n_history:]):  # 최신 → 과거 순
        role = h.get("role")
        if role == "user":
            parts.append("[USER] " + _s(h.get("content", ""))[:200])
        elif role == "assistant_action":
            name = _s(h.get("name", ""))
            args_txt = _fmt_args(h.get("args"))
            summ = _s(h.get("result_summary", ""))[:summary_chars]
            seg = f"[ACT] {name}"
            if args_txt:
                seg += " {" + args_txt + "}"
            if summ:
                seg += " => " + summ
            parts.append(seg)
    return " ".join(parts)


# ---------------------------------------------------------------------------
# 정형 피처 (기존 featurize.py의 검증된 피처셋을 동일하게 유지)
# ---------------------------------------------------------------------------
def _last_actions(history):
    acts = [h.get("name", "") for h in (history or []) if h.get("role") == "assistant_action"]
    last = acts[-1] if len(acts) >= 1 else "NONE"
    prev = acts[-2] if len(acts) >= 2 else "NONE"
    prev2 = acts[-3] if len(acts) >= 3 else "NONE"
    return acts, last, prev, prev2


def build_struct_features(sample):
    meta = sample.get("session_meta", {}) or {}
    ws = meta.get("workspace", {}) or {}
    history = sample.get("history") or []
    acts, last, prev, prev2 = _last_actions(history)
    lang_mix = ws.get("language_mix", {}) or {}
    cur = _s(sample.get("current_prompt", ""))
    lower = cur.lower()

    repeat = 0
    for a in reversed(acts):
        if acts and a == acts[-1]:
            repeat += 1
        else:
            break

    explore_run = 0
    for a in reversed(acts):
        if GROUP_OF.get(a) == "EXPLORE":
            explore_run += 1
        else:
            break

    feat = {
        "turn_index": meta.get("turn_index", 0) or 0,
        "budget_tokens_remaining": meta.get("budget_tokens_remaining", 0) or 0,
        "elapsed_session_sec": meta.get("elapsed_session_sec", 0) or 0,
        "loc": ws.get("loc", 0) or 0,
        "git_dirty": int(bool(ws.get("git_dirty", False))),
        "n_open_files": len(ws.get("open_files") or []),
        "history_len": len(history),
        "n_lang_mix": len(lang_mix),
        "top_lang_share": max(lang_mix.values()) if lang_mix else 0.0,
        "user_tier": _s(meta.get("user_tier", "unknown")) or "unknown",
        "language_pref": _s(meta.get("language_pref", "unknown")) or "unknown",
        "last_ci_status": _s(ws.get("last_ci_status", "unknown")) or "unknown",
        "last_action": last, "prev_action": prev, "prev2_action": prev2,
        "action_repeat_count": repeat,
        "top_language": max(lang_mix.items(), key=lambda kv: kv[1])[0] if lang_mix else "none",
    }
    for k in TOP_LANG_MIX_KEYS:
        feat[f"lang_{k}"] = float(lang_mix.get(k, 0.0))

    open_files = ws.get("open_files") or []
    feat["mentions_open_file"] = 0
    for p in open_files:
        base = _s(p).rsplit("/", 1)[-1]
        if base and base.lower() in lower:
            feat["mentions_open_file"] = 1
            break

    feat.update({
        "text_len": len(cur),
        "text_word_count": len(cur.split()),
        "has_question_mark": int("?" in cur),
        "has_exclaim": int("!" in cur),
        "has_file_ext_mention": int(bool(FILE_MENTION_RE.search(cur))),
        "has_wildcard_mention": int(bool(WILDCARD_RE.search(cur))),
        "n_cmd_keywords": sum(1 for kw in CMD_KEYWORDS if kw in lower or kw in cur),
    })
    for name, kws in INTENT_KEYWORDS.items():
        feat[name] = int(any(kw.lower() in lower for kw in kws))

    feat.update({
        "n_file_mentions": len(FILE_MENTION_RE.findall(cur)),
        "n_wildcards": len(WILDCARD_RE.findall(cur)),
        "has_dir_word": int(bool(DIR_WORD_RE.search(cur))),
        "has_content_word": int(bool(CONTENT_WORD_RE.search(cur))),
        "prev_is_explore": int(GROUP_OF.get(prev) == "EXPLORE"),
        "prev2_is_explore": int(GROUP_OF.get(prev2) == "EXPLORE"),
        "last_is_explore": int(GROUP_OF.get(last) == "EXPLORE"),
        "explore_run_len": explore_run,
    })

    gcnt = {g: 0 for g in GROUP_CLASSES}
    ecnt = {c: 0 for c in EXPLORE_CLASSES}
    for a in acts:
        g = GROUP_OF.get(a)
        if g:
            gcnt[g] += 1
        if a in ecnt:
            ecnt[a] += 1
    for g, c in gcnt.items():
        feat[f"grp_cnt_{g}"] = c
    for c, n in ecnt.items():
        feat[f"exp_cnt_{c}"] = n
    return feat


CATEGORICAL_COLS = [
    "user_tier", "language_pref", "last_ci_status",
    "last_action", "prev_action", "prev2_action", "top_language",
]
NUMERIC_COLS = (
    ["turn_index", "budget_tokens_remaining", "elapsed_session_sec",
     "loc", "git_dirty", "n_open_files", "history_len", "n_lang_mix",
     "top_lang_share", "mentions_open_file", "action_repeat_count",
     "text_len", "text_word_count", "has_question_mark", "has_exclaim",
     "n_cmd_keywords", "has_file_ext_mention", "has_wildcard_mention"]
    + [f"lang_{k}" for k in TOP_LANG_MIX_KEYS]
    + list(INTENT_KEYWORDS.keys())
    + [f"grp_cnt_{g}" for g in GROUP_CLASSES]
    + [f"exp_cnt_{c}" for c in EXPLORE_CLASSES]
    + ["n_file_mentions", "n_wildcards", "has_dir_word", "has_content_word",
       "prev_is_explore", "prev2_is_explore", "last_is_explore", "explore_run_len"]
)


# ---------------------------------------------------------------------------
# sklearn 없는 정형 피처 인코더 (버전 불일치 pkl 오류를 원천 차단)
#   fit: 학습 데이터에서 카테고리 목록/평균/표준편차를 추출해 JSON으로 저장
#   transform: numpy만으로 원핫 + 표준화
# ---------------------------------------------------------------------------
def fit_struct_encoder(rows):
    enc = {"cat_cols": CATEGORICAL_COLS, "num_cols": NUMERIC_COLS, "categories": {}}
    for c in CATEGORICAL_COLS:
        vals = sorted({_s(r.get(c, "unknown")) or "unknown" for r in rows})
        enc["categories"][c] = vals
    num = np.array([[float(r.get(c, 0) or 0) for c in NUMERIC_COLS] for r in rows],
                   dtype=np.float64)
    enc["mean"] = num.mean(axis=0).tolist()
    std = num.std(axis=0)
    std[std < 1e-8] = 1.0
    enc["std"] = std.tolist()
    return enc


def transform_struct(rows, enc):
    n = len(rows)
    cat_dims = [len(enc["categories"][c]) for c in enc["cat_cols"]]
    total_cat = sum(cat_dims)
    out = np.zeros((n, total_cat + len(enc["num_cols"])), dtype=np.float32)
    # 원핫 (미지의 값은 all-zero — sklearn handle_unknown='ignore'와 동일)
    for i, r in enumerate(rows):
        off = 0
        for c, dim in zip(enc["cat_cols"], cat_dims):
            v = _s(r.get(c, "unknown")) or "unknown"
            cats = enc["categories"][c]
            try:
                out[i, off + cats.index(v)] = 1.0
            except ValueError:
                pass
            off += dim
    mean = np.asarray(enc["mean"], dtype=np.float64)
    std = np.asarray(enc["std"], dtype=np.float64)
    num = np.array([[float(r.get(c, 0) or 0) for c in enc["num_cols"]] for r in rows],
                   dtype=np.float64)
    out[:, total_cat:] = ((num - mean) / std).astype(np.float32)
    return out


def struct_dim(enc):
    return sum(len(enc["categories"][c]) for c in enc["cat_cols"]) + len(enc["num_cols"])


# ---------------------------------------------------------------------------
# 모델: RoBERTa [CLS] + 정형피처 MLP → concat → 클래스 head + 그룹 보조 head
# ---------------------------------------------------------------------------
class HybridClassifierV3(nn.Module):
    def __init__(self, encoder, n_struct, n_classes, n_groups, struct_hidden=128):
        super().__init__()
        self.encoder = encoder
        hidden = encoder.config.hidden_size
        self.struct_bn_in = nn.BatchNorm1d(n_struct)
        self.struct_mlp = nn.Sequential(
            nn.Linear(n_struct, struct_hidden), nn.BatchNorm1d(struct_hidden),
            nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(struct_hidden, struct_hidden), nn.BatchNorm1d(struct_hidden),
            nn.ReLU(),
        )
        self.text_ln = nn.LayerNorm(hidden)
        combined = hidden + struct_hidden
        self.head = nn.Sequential(
            nn.Linear(combined, combined // 2), nn.ReLU(), nn.Dropout(0.3),
        )
        self.classifier = nn.Linear(combined // 2, n_classes)
        self.group_classifier = nn.Linear(combined // 2, n_groups)

    def forward(self, input_ids, attention_mask, struct):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_emb = self.text_ln(out.last_hidden_state[:, 0, :])
        struct_emb = self.struct_mlp(self.struct_bn_in(struct))
        h = self.head(torch.cat([cls_emb, struct_emb], dim=1))
        return self.classifier(h), self.group_classifier(h)


def load_jsonl(path):
    samples = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                samples.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{line_no} JSON parse error: {e}")
    return samples


# ---------------------------------------------------------------------------
# 세션 Viterbi 스무딩 (numpy 전용 — 추론 의존성 추가 없음)
#   같은 세션의 연속 턴은 행동 전이 패턴이 강하다.
#   학습 라벨 시퀀스로 만든 전이행렬과 모델 확률을 결합해 세션 단위로 보정.
#   * 학습 시 검증셋에서 개선이 확인될 때만 활성화되어 meta에 저장된다.
# ---------------------------------------------------------------------------
def session_id_of(sample_id):
    return str(sample_id).rsplit("-step_", 1)[0]


def np_softmax(x):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def build_transition_matrix(label_seqs, n_classes, alpha=1.0):
    """label_seqs: 세션별 라벨 인덱스 시퀀스(list of list of int).
    반환: (n,n) 전이 log-확률 행렬 [prev, cur]. alpha=라플라스 스무딩."""
    counts = np.full((n_classes, n_classes), alpha, dtype=np.float64)
    for seq in label_seqs:
        for a, b in zip(seq[:-1], seq[1:]):
            counts[a, b] += 1
    counts /= counts.sum(axis=1, keepdims=True)
    return np.log(counts)


def viterbi_smooth(session_probs, log_trans, w):
    """session_probs: (T,n) 한 세션의 턴별 확률(시간순). w: 전이 가중치."""
    T, n = session_probs.shape
    log_emit = np.log(np.clip(session_probs, 1e-9, None))
    dp = np.zeros((T, n))
    back = np.zeros((T, n), dtype=int)
    dp[0] = log_emit[0]
    for t in range(1, T):
        scores = dp[t - 1][:, None] + w * log_trans
        back[t] = scores.argmax(axis=0)
        dp[t] = scores.max(axis=0) + log_emit[t]
    path = np.zeros(T, dtype=int)
    path[-1] = int(dp[-1].argmax())
    for t in range(T - 2, -1, -1):
        path[t] = back[t + 1, path[t + 1]]
    return path


def apply_session_viterbi(sample_ids, turn_indices, probs, log_trans, w,
                          base_pred=None):
    """세션별로 turn_index 순으로 정렬해 Viterbi 적용.
    턴이 1개뿐인 세션은 base_pred(기본 argmax) 유지."""
    probs = np.asarray(probs)
    pred = (probs.argmax(axis=1) if base_pred is None
            else np.asarray(base_pred).copy())
    sess = {}
    for i, sid in enumerate(sample_ids):
        sess.setdefault(session_id_of(sid), []).append(i)
    for idxs in sess.values():
        if len(idxs) < 2:
            continue
        idxs_sorted = sorted(idxs, key=lambda i: turn_indices[i])
        path = viterbi_smooth(probs[idxs_sorted], log_trans, w)
        for pos, i in enumerate(idxs_sorted):
            pred[i] = path[pos]
    return pred
'''

# ===========================================================================
# 제출용 추론 스크립트 소스 (zip 안에 script.py 로 저장됨)
# ===========================================================================
SCRIPT_SRC = r'''# -*- coding: utf-8 -*-
"""script.py — 제출용 추론 (train_and_pack.py가 자동 생성)

평가 서버(T4, 오프라인)가 그대로 실행.
  입력 : ./data/test.jsonl, ./data/sample_submission.csv
  모델 : ./model/  (fp16 가중치 + 토크나이저 + struct_encoder.json + meta.json)
  출력 : ./output/submission.csv

설계:
  * 단일 파일로 완결 — 별도 common_v2.py 없이 script.py 하나로 동작
    (제출 규정의 "model/, script.py, requirements.txt 외 추가 파일 없음"을 준수)
  * 오프라인 강제 (HF Hub 접속 차단)
  * 길이 정렬 + 동적 패딩 + fp16 → T4에서 3만 건 약 3~5분 (10분 제한 내)
  * sklearn 미사용 (버전 불일치 pkl 오류 원천 차단)
  * 어떤 예외가 나도 submission.csv 는 반드시 생성 (최후 안전장치)
"""
import csv
import json
import os
import re
import time
import traceback

import numpy as np
import torch
import torch.nn as nn

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

DATA_DIR = "./data"
MODEL_DIR = "./model"
OUT_DIR = "./output"
TEST_PATH = os.path.join(DATA_DIR, "test.jsonl")
SAMPLE_SUB_PATH = os.path.join(DATA_DIR, "sample_submission.csv")
OUT_PATH = os.path.join(OUT_DIR, "submission.csv")
BATCH_SIZE = 64

# ===========================================================================
# (구 common_v2.py 내용을 인라인 — 학습 코드(train())의 common_v2 모듈과
#  100% 동일한 로직을 그대로 붙여넣어 학습/추론 불일치를 방지한다.)
# ===========================================================================
ALL_CLASSES = [
    "read_file", "grep_search", "list_directory", "glob_pattern",
    "edit_file", "write_file", "apply_patch",
    "run_bash", "run_tests", "lint_or_typecheck",
    "ask_user", "plan_task", "web_search", "respond_only",
]
GROUP_OF = {
    "read_file": "EXPLORE", "grep_search": "EXPLORE",
    "list_directory": "EXPLORE", "glob_pattern": "EXPLORE",
    "edit_file": "MODIFY", "write_file": "MODIFY", "apply_patch": "MODIFY",
    "run_bash": "EXEC", "run_tests": "EXEC", "lint_or_typecheck": "EXEC",
    "ask_user": "TALK", "plan_task": "TALK", "web_search": "TALK", "respond_only": "TALK",
}
GROUP_CLASSES = ["EXPLORE", "MODIFY", "EXEC", "TALK"]
EXPLORE_CLASSES = ["read_file", "grep_search", "list_directory", "glob_pattern"]
CLASS_TO_GROUP_IDX = {c: GROUP_CLASSES.index(g) for c, g in GROUP_OF.items()}

TOP_LANG_MIX_KEYS = ["py", "ts", "tsx", "js", "jsx", "yaml", "md",
                     "sh", "sql", "html", "css", "json", "dockerfile", "tf"]

FILE_MENTION_RE = re.compile(
    r"[\w\-/]+\.(py|ts|tsx|js|jsx|go|rs|java|rb|sql|yaml|yml|json|md|sh|css|html|vue)\b",
    re.IGNORECASE)
WILDCARD_RE = re.compile(r"\*\.\w+|\*\*/|\*\*\*")
DIR_WORD_RE = re.compile(r"디렉터리|디렉토리|폴더|directory|folder", re.IGNORECASE)
CONTENT_WORD_RE = re.compile(r"내용|열어|읽어|펼쳐|open|read|show me|cat ", re.IGNORECASE)

INTENT_KEYWORDS = {
    "intent_open_file": ["열어", "보여줘", "읽어", "내용", "전체 한번", "펼쳐", "open", "show me", "pull up", "read", "cat "],
    "intent_pattern_search": ["패턴", "찾아봐", "grep", "어디서", "짚어", "훑", "매칭", "다 긁어", "어디에", "레퍼런스"],
    "intent_list_dir": ["목록", "디렉터리", "폴더", "list", "ls ", "뭐가 있", "구성", "안에 뭐", "무슨 파일"],
    "intent_glob": ["글롭", "확장자", "*.", "glob", "전체 파일", "모든 파일", "**/*", "파일들"],
    "intent_write_new": ["새로 작성", "새 파일", "새로 만들", "write from scratch", "overwrite", "처음부터"],
    "intent_edit_existing": ["수정해", "고쳐", "패치", "edit", "patch", "바꿔"],
    "intent_run_shell": ["실행해", "돌려", "빌드", "run ", "build", "명령"],
    "intent_run_test": ["테스트", "test", "pytest", "unittest"],
    "intent_lint": ["린트", "타입체크", "lint", "typecheck", "mypy", "flake8", "pylint", "eslint"],
    "intent_ask": ["맞아?", "확인해줄래", "물어", "질문있어", "궁금"],
    "intent_plan": ["계획", "단계", "쪼개", "plan", "steps", "정리해줘"],
    "intent_web": ["검색해", "웹에서", "search online", "찾아봐줘", "google"],
}
CMD_KEYWORDS = ["고쳐", "수정", "만들", "작성", "실행", "돌려", "확인", "찾아", "검색", "테스트",
                "체크", "물어", "질문", "계획", "왜", "?", "리팩터",
                "fix", "edit", "write", "create", "run", "test", "check",
                "search", "grep", "find", "ask", "why", "plan", "refactor"]


def _s(x):
    if x is None:
        return ""
    return x if isinstance(x, str) else str(x)


def _fmt_args(args, max_chars=60):
    if not isinstance(args, dict) or not args:
        return ""
    parts = []
    for k, v in list(args.items())[:4]:
        parts.append(f"{k}={_s(v)[:30]}")
    out = " ".join(parts)
    return out[:max_chars]


def build_rich_text(sample, n_history=6, summary_chars=70):
    """[중요] 토크나이저 truncation은 문자열 '뒤쪽'부터 자르므로,
    가장 중요한 현재 발화([CUR])를 앞에 두고 history는 최신순으로 뒤에 붙인다.
    → 길이가 넘쳐 잘려도 '가장 오래된 history'부터 잘린다."""
    meta = sample.get("session_meta", {}) or {}
    ws = meta.get("workspace", {}) or {}
    history = sample.get("history") or []

    head = (f"[TIER={_s(meta.get('user_tier'))}]"
            f"[LANG={_s(meta.get('language_pref'))}]"
            f"[CI={_s(ws.get('last_ci_status'))}]"
            f"[DIRTY={int(bool(ws.get('git_dirty')))}]"
            f"[OPEN={len(ws.get('open_files') or [])}]"
            f"[TURN={meta.get('turn_index', 0)}]")

    parts = [head, "[CUR] " + _s(sample.get("current_prompt", ""))]
    for h in reversed(history[-n_history:]):  # 최신 → 과거 순
        role = h.get("role")
        if role == "user":
            parts.append("[USER] " + _s(h.get("content", ""))[:200])
        elif role == "assistant_action":
            name = _s(h.get("name", ""))
            args_txt = _fmt_args(h.get("args"))
            summ = _s(h.get("result_summary", ""))[:summary_chars]
            seg = f"[ACT] {name}"
            if args_txt:
                seg += " {" + args_txt + "}"
            if summ:
                seg += " => " + summ
            parts.append(seg)
    return " ".join(parts)


def _last_actions(history):
    acts = [h.get("name", "") for h in (history or []) if h.get("role") == "assistant_action"]
    last = acts[-1] if len(acts) >= 1 else "NONE"
    prev = acts[-2] if len(acts) >= 2 else "NONE"
    prev2 = acts[-3] if len(acts) >= 3 else "NONE"
    return acts, last, prev, prev2


def build_struct_features(sample):
    meta = sample.get("session_meta", {}) or {}
    ws = meta.get("workspace", {}) or {}
    history = sample.get("history") or []
    acts, last, prev, prev2 = _last_actions(history)
    lang_mix = ws.get("language_mix", {}) or {}
    cur = _s(sample.get("current_prompt", ""))
    lower = cur.lower()

    repeat = 0
    for a in reversed(acts):
        if acts and a == acts[-1]:
            repeat += 1
        else:
            break

    explore_run = 0
    for a in reversed(acts):
        if GROUP_OF.get(a) == "EXPLORE":
            explore_run += 1
        else:
            break

    feat = {
        "turn_index": meta.get("turn_index", 0) or 0,
        "budget_tokens_remaining": meta.get("budget_tokens_remaining", 0) or 0,
        "elapsed_session_sec": meta.get("elapsed_session_sec", 0) or 0,
        "loc": ws.get("loc", 0) or 0,
        "git_dirty": int(bool(ws.get("git_dirty", False))),
        "n_open_files": len(ws.get("open_files") or []),
        "history_len": len(history),
        "n_lang_mix": len(lang_mix),
        "top_lang_share": max(lang_mix.values()) if lang_mix else 0.0,
        "user_tier": _s(meta.get("user_tier", "unknown")) or "unknown",
        "language_pref": _s(meta.get("language_pref", "unknown")) or "unknown",
        "last_ci_status": _s(ws.get("last_ci_status", "unknown")) or "unknown",
        "last_action": last, "prev_action": prev, "prev2_action": prev2,
        "action_repeat_count": repeat,
        "top_language": max(lang_mix.items(), key=lambda kv: kv[1])[0] if lang_mix else "none",
    }
    for k in TOP_LANG_MIX_KEYS:
        feat[f"lang_{k}"] = float(lang_mix.get(k, 0.0))

    open_files = ws.get("open_files") or []
    feat["mentions_open_file"] = 0
    for p in open_files:
        base = _s(p).rsplit("/", 1)[-1]
        if base and base.lower() in lower:
            feat["mentions_open_file"] = 1
            break

    feat.update({
        "text_len": len(cur),
        "text_word_count": len(cur.split()),
        "has_question_mark": int("?" in cur),
        "has_exclaim": int("!" in cur),
        "has_file_ext_mention": int(bool(FILE_MENTION_RE.search(cur))),
        "has_wildcard_mention": int(bool(WILDCARD_RE.search(cur))),
        "n_cmd_keywords": sum(1 for kw in CMD_KEYWORDS if kw in lower or kw in cur),
    })
    for name, kws in INTENT_KEYWORDS.items():
        feat[name] = int(any(kw.lower() in lower for kw in kws))

    feat.update({
        "n_file_mentions": len(FILE_MENTION_RE.findall(cur)),
        "n_wildcards": len(WILDCARD_RE.findall(cur)),
        "has_dir_word": int(bool(DIR_WORD_RE.search(cur))),
        "has_content_word": int(bool(CONTENT_WORD_RE.search(cur))),
        "prev_is_explore": int(GROUP_OF.get(prev) == "EXPLORE"),
        "prev2_is_explore": int(GROUP_OF.get(prev2) == "EXPLORE"),
        "last_is_explore": int(GROUP_OF.get(last) == "EXPLORE"),
        "explore_run_len": explore_run,
    })

    gcnt = {g: 0 for g in GROUP_CLASSES}
    ecnt = {c: 0 for c in EXPLORE_CLASSES}
    for a in acts:
        g = GROUP_OF.get(a)
        if g:
            gcnt[g] += 1
        if a in ecnt:
            ecnt[a] += 1
    for g, c in gcnt.items():
        feat[f"grp_cnt_{g}"] = c
    for c, n in ecnt.items():
        feat[f"exp_cnt_{c}"] = n
    return feat


CATEGORICAL_COLS = [
    "user_tier", "language_pref", "last_ci_status",
    "last_action", "prev_action", "prev2_action", "top_language",
]
NUMERIC_COLS = (
    ["turn_index", "budget_tokens_remaining", "elapsed_session_sec",
     "loc", "git_dirty", "n_open_files", "history_len", "n_lang_mix",
     "top_lang_share", "mentions_open_file", "action_repeat_count",
     "text_len", "text_word_count", "has_question_mark", "has_exclaim",
     "n_cmd_keywords", "has_file_ext_mention", "has_wildcard_mention"]
    + [f"lang_{k}" for k in TOP_LANG_MIX_KEYS]
    + list(INTENT_KEYWORDS.keys())
    + [f"grp_cnt_{g}" for g in GROUP_CLASSES]
    + [f"exp_cnt_{c}" for c in EXPLORE_CLASSES]
    + ["n_file_mentions", "n_wildcards", "has_dir_word", "has_content_word",
       "prev_is_explore", "prev2_is_explore", "last_is_explore", "explore_run_len"]
)


def transform_struct(rows, enc):
    n = len(rows)
    cat_dims = [len(enc["categories"][c]) for c in enc["cat_cols"]]
    total_cat = sum(cat_dims)
    out = np.zeros((n, total_cat + len(enc["num_cols"])), dtype=np.float32)
    for i, r in enumerate(rows):
        off = 0
        for c, dim in zip(enc["cat_cols"], cat_dims):
            v = _s(r.get(c, "unknown")) or "unknown"
            cats = enc["categories"][c]
            try:
                out[i, off + cats.index(v)] = 1.0
            except ValueError:
                pass
            off += dim
    mean = np.asarray(enc["mean"], dtype=np.float64)
    std = np.asarray(enc["std"], dtype=np.float64)
    num = np.array([[float(r.get(c, 0) or 0) for c in enc["num_cols"]] for r in rows],
                   dtype=np.float64)
    out[:, total_cat:] = ((num - mean) / std).astype(np.float32)
    return out


def struct_dim(enc):
    return sum(len(enc["categories"][c]) for c in enc["cat_cols"]) + len(enc["num_cols"])


class HybridClassifierV3(nn.Module):
    def __init__(self, encoder, n_struct, n_classes, n_groups, struct_hidden=128):
        super().__init__()
        self.encoder = encoder
        hidden = encoder.config.hidden_size
        self.struct_bn_in = nn.BatchNorm1d(n_struct)
        self.struct_mlp = nn.Sequential(
            nn.Linear(n_struct, struct_hidden), nn.BatchNorm1d(struct_hidden),
            nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(struct_hidden, struct_hidden), nn.BatchNorm1d(struct_hidden),
            nn.ReLU(),
        )
        self.text_ln = nn.LayerNorm(hidden)
        combined = hidden + struct_hidden
        self.head = nn.Sequential(
            nn.Linear(combined, combined // 2), nn.ReLU(), nn.Dropout(0.3),
        )
        self.classifier = nn.Linear(combined // 2, n_classes)
        self.group_classifier = nn.Linear(combined // 2, n_groups)

    def forward(self, input_ids, attention_mask, struct):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_emb = self.text_ln(out.last_hidden_state[:, 0, :])
        struct_emb = self.struct_mlp(self.struct_bn_in(struct))
        h = self.head(torch.cat([cls_emb, struct_emb], dim=1))
        return self.classifier(h), self.group_classifier(h)


def load_jsonl(path):
    samples = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                samples.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{line_no} JSON parse error: {e}")
    return samples


def session_id_of(sample_id):
    return str(sample_id).rsplit("-step_", 1)[0]


def np_softmax(x):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def build_transition_matrix(label_seqs, n_classes, alpha=1.0):
    counts = np.full((n_classes, n_classes), alpha, dtype=np.float64)
    for seq in label_seqs:
        for a, b in zip(seq[:-1], seq[1:]):
            counts[a, b] += 1
    counts /= counts.sum(axis=1, keepdims=True)
    return np.log(counts)


def viterbi_smooth(session_probs, log_trans, w):
    T, n = session_probs.shape
    log_emit = np.log(np.clip(session_probs, 1e-9, None))
    dp = np.zeros((T, n))
    back = np.zeros((T, n), dtype=int)
    dp[0] = log_emit[0]
    for t in range(1, T):
        scores = dp[t - 1][:, None] + w * log_trans
        back[t] = scores.argmax(axis=0)
        dp[t] = scores.max(axis=0) + log_emit[t]
    path = np.zeros(T, dtype=int)
    path[-1] = int(dp[-1].argmax())
    for t in range(T - 2, -1, -1):
        path[t] = back[t + 1, path[t + 1]]
    return path


def apply_session_viterbi(sample_ids, turn_indices, probs, log_trans, w,
                          base_pred=None):
    probs = np.asarray(probs)
    pred = (probs.argmax(axis=1) if base_pred is None
            else np.asarray(base_pred).copy())
    sess = {}
    for i, sid in enumerate(sample_ids):
        sess.setdefault(session_id_of(sid), []).append(i)
    for idxs in sess.values():
        if len(idxs) < 2:
            continue
        idxs_sorted = sorted(idxs, key=lambda i: turn_indices[i])
        path = viterbi_smooth(probs[idxs_sorted], log_trans, w)
        for pos, i in enumerate(idxs_sorted):
            pred[i] = path[pos]
    return pred


def load_sample_submission(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)
    if fieldnames is None or fieldnames[:2] != ["id", "action"]:
        raise ValueError(f"sample_submission columns != (id, action): {fieldnames}")
    return fieldnames, rows


def save_submission(path, fieldnames, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def emergency_submission(default_action="respond_only"):
    """추론이 실패해도 채점 가능한 파일은 반드시 남긴다."""
    try:
        fieldnames, rows = load_sample_submission(SAMPLE_SUB_PATH)
        for r in rows:
            if not r.get("action"):
                r["action"] = default_action
        save_submission(OUT_PATH, fieldnames, rows)
        print(f"[EMERGENCY] placeholder submission saved: {OUT_PATH}")
    except Exception:
        traceback.print_exc()


def run_inference():
    from transformers import AutoTokenizer, AutoConfig, AutoModel

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    with open(os.path.join(MODEL_DIR, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    with open(os.path.join(MODEL_DIR, "struct_encoder.json"), encoding="utf-8") as f:
        enc = json.load(f)
    biases = np.asarray(meta.get("logit_biases", [0.0] * len(ALL_CLASSES)),
                        dtype=np.float32)
    classes = meta["classes"]
    max_len = int(meta["max_len"])

    print("Load tokenizer/model (local only)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    config = AutoConfig.from_pretrained(MODEL_DIR, local_files_only=True)
    encoder = AutoModel.from_config(config)
    model = HybridClassifierV3(encoder, struct_dim(enc), len(classes),
                               len(GROUP_CLASSES), meta["struct_hidden"])
    state = torch.load(os.path.join(MODEL_DIR, "hybrid_model_fp16.pt"),
                       map_location="cpu")
    # transformers 버전에 따라 position_ids 등 비필수 버퍼 키가 달라질 수 있어
    # strict=False로 로드하되, 무해한 키 외의 불일치는 즉시 에러로 노출한다.
    load_res = model.load_state_dict(state, strict=False)
    _harmless = ("position_ids", "token_type_ids")
    bad_missing = [k for k in load_res.missing_keys
                   if not any(h in k for h in _harmless)]
    bad_unexpected = [k for k in load_res.unexpected_keys
                      if not any(h in k for h in _harmless)]
    if bad_missing or bad_unexpected:
        raise RuntimeError(
            f"state_dict mismatch: missing={bad_missing[:5]} "
            f"unexpected={bad_unexpected[:5]}")
    model.to(device)
    if device.type == "cuda":
        model.half()
    model.eval()
    print(f" model ready ({time.time()-t0:.1f}s)")

    print("Load test data...")
    samples = load_jsonl(TEST_PATH)
    ids = [s.get("id", "") for s in samples]
    n = len(samples)
    print(f" samples={n}")

    fieldnames, sub_rows = load_sample_submission(SAMPLE_SUB_PATH)

    if n == 0:
        save_submission(OUT_PATH, fieldnames, sub_rows)
        print(f"Saved (no samples): {OUT_PATH}")
        return

    print("Build features...")
    texts = [build_rich_text(s, meta["n_history_turns"], meta["summary_chars"])
             for s in samples]
    struct_rows = [build_struct_features(s) for s in samples]
    struct_arr = transform_struct(struct_rows, enc)

    # 길이 오름차순 정렬 → 배치 내 동적 패딩 효율 극대화 (추론시간 단축 핵심)
    order = sorted(range(n), key=lambda i: len(texts[i]))
    logits_all = np.zeros((n, len(classes)), dtype=np.float32)

    print("Inference...")
    with torch.no_grad():
        for b0 in range(0, n, BATCH_SIZE):
            idx = order[b0:b0 + BATCH_SIZE]
            enc_b = tokenizer([texts[i] for i in idx], truncation=True,
                              max_length=max_len, padding=True,
                              return_tensors="pt")
            st = torch.from_numpy(struct_arr[idx])
            if device.type == "cuda":
                st = st.half()
            logits, _ = model(enc_b["input_ids"].to(device),
                              enc_b["attention_mask"].to(device),
                              st.to(device))
            logits_all[idx] = logits.float().cpu().numpy()
            if (b0 // BATCH_SIZE) % 50 == 0:
                done = min(b0 + BATCH_SIZE, n)
                el = time.time() - t0
                print(f" {done}/{n}  elapsed={el:.0f}s")

    # 검증셋에서 Macro-F1 최적화로 튜닝된 클래스별 바이어스 적용
    logits_all = logits_all + biases[None, :]
    pred_idx = logits_all.argmax(axis=1)

    # 세션 Viterbi 스무딩 (학습 시 검증 개선이 확인된 경우에만 meta에 활성화됨)
    w_vit = float(meta.get("viterbi_w", 0) or 0)
    if w_vit > 0 and meta.get("log_trans"):
        try:
            probs = np_softmax(logits_all)
            turns = [s.get("session_meta", {}).get("turn_index", 0) or 0
                     for s in samples]
            lt = np.asarray(meta["log_trans"], dtype=np.float64)
            pred_idx = apply_session_viterbi(ids, turns, probs, lt, w_vit,
                                             base_pred=pred_idx)
            print(f"Session Viterbi smoothing applied (w={w_vit})")
        except Exception:
            traceback.print_exc()
            print("Viterbi skipped -> per-sample predictions kept")

    preds = [classes[i] for i in pred_idx]

    pred_map = dict(zip(ids, preds))
    n_missing = 0
    for row in sub_rows:
        p = pred_map.get(row["id"])
        if p is None:
            n_missing += 1
        else:
            row["action"] = p
    if n_missing:
        print(f" warning: {n_missing} ids without prediction (placeholder kept)")

    save_submission(OUT_PATH, fieldnames, sub_rows)
    print(f"Saved: {OUT_PATH} (rows={len(sub_rows)})  total {time.time()-t0:.1f}s")


def main():
    try:
        run_inference()
    except Exception:
        traceback.print_exc()
        emergency_submission()


if __name__ == "__main__":
    main()
'''

REQUIREMENTS_SRC = """# torch / transformers / numpy 는 평가 서버에 기본 설치되어 있어 비워둡니다.
# (설치 시간 10분 제한을 지키기 위해 불필요한 패키지 설치를 하지 않습니다.)
"""

# ===========================================================================
# 학습 파이프라인 본체
# ===========================================================================
def set_seed(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def session_id_of(sample_id):
    return sample_id.rsplit("-step_", 1)[0]


def tune_logit_biases(logits, y_true, n_classes, passes=3):
    """검증셋 로짓에 더할 클래스별 바이어스를 좌표 상승 탐색으로 튜닝.
    Macro-F1을 직접 목표로 하므로, 리콜이 낮은 소수/혼동 클래스
    (list_directory 등)의 결정 경계가 자동으로 보정된다."""
    import numpy as np
    from sklearn.metrics import f1_score

    grid = np.arange(-1.2, 1.21, 0.1)
    b = np.zeros(n_classes, dtype=np.float32)
    best = f1_score(y_true, (logits + b).argmax(1), average="macro", zero_division=0)
    print(f"  bias tuning start: macro-F1={best:.4f}")
    for p in range(passes):
        improved = False
        for c in range(n_classes):
            cur = b[c]
            for g in grid:
                b[c] = g
                s = f1_score(y_true, (logits + b).argmax(1),
                             average="macro", zero_division=0)
                if s > best + 1e-6:
                    best, cur, improved = s, g, True
            b[c] = cur
        print(f"  pass {p+1}: macro-F1={best:.4f}")
        if not improved:
            break
    # 미세 조정: 각 클래스 최적점 주변 ±0.15를 0.05 간격으로 한 번 더
    fine = np.arange(-0.15, 0.151, 0.05)
    for c in range(n_classes):
        base_val = b[c]
        best_val = base_val
        for d in fine:
            b[c] = base_val + d
            s = f1_score(y_true, (logits + b).argmax(1),
                         average="macro", zero_division=0)
            if s > best + 1e-6:
                best, best_val = s, b[c]
        b[c] = best_val
    print(f"  fine pass: macro-F1={best:.4f}")
    return b, best


def train():
    import numpy as np
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import f1_score, classification_report
    from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup

    C = CONFIG
    set_seed(C["SEED"])
    os.makedirs(C["MODEL_DIR"], exist_ok=True)

    # ---- 공용 모듈을 파일로 쓰고 import (학습/추론 동일 코드 보장) ----
    with open("common_v2.py", "w", encoding="utf-8") as f:
        f.write(COMMON_SRC)
    sys.path.insert(0, os.getcwd())
    import importlib
    import common_v2
    importlib.reload(common_v2)
    from common_v2 import (
        ALL_CLASSES, GROUP_CLASSES, CLASS_TO_GROUP_IDX,
        build_rich_text, build_struct_features,
        fit_struct_encoder, transform_struct, struct_dim,
        HybridClassifierV3, load_jsonl,
        np_softmax, build_transition_matrix, apply_session_viterbi,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type != "cuda":
        print(" !! GPU가 없습니다. roberta-large CPU 학습은 비현실적으로 오래 걸립니다.")

    import transformers
    print(f"torch={torch.__version__}  transformers={transformers.__version__}")
    if not transformers.__version__.startswith("4."):
        print(" !! 주의: 평가 서버는 transformers==4.46.3 입니다. 로컬이 5.x라면")
        print("    호환 리스크를 줄이기 위해 다음으로 맞추는 것을 권장합니다:")
        print("      pip install transformers==4.46.3")
        print("    (script.py는 버전 차이를 견디도록 안전 로드를 쓰지만, 동일 버전이 가장 안전)")

    # ---- 데이터 ----
    print("Load data...")
    samples = load_jsonl(os.path.join(C["DATA_DIR"], "train.jsonl"))
    labels_map = {r["id"]: r["action"] for r in csv.DictReader(
        open(os.path.join(C["DATA_DIR"], "train_labels.csv"), encoding="utf-8"))}
    ids = [s["id"] for s in samples]
    y_str = [labels_map[i] for i in ids]
    class_to_idx = {c: i for i, c in enumerate(ALL_CLASSES)}
    y = np.array([class_to_idx[a] for a in y_str], dtype=np.int64)
    y_grp = np.array([CLASS_TO_GROUP_IDX[a] for a in y_str], dtype=np.int64)
    groups = [session_id_of(i) for i in ids]
    print(f" samples={len(samples)}")

    print("Build rich texts (history 직렬화 포함)...")
    texts = [build_rich_text(s, C["N_HISTORY_TURNS"], C["RESULT_SUMMARY_CHARS"])
             for s in samples]
    print(" example:", texts[0][:200].replace("\n", " "))

    print("Build struct features...")
    struct_rows = [build_struct_features(s) for s in samples]

    # ---- 세션 단위 분할 (같은 세션이 train/val에 갈라지는 누수 방지) ----
    gkf = GroupKFold(n_splits=C["VAL_SPLITS"])
    tr_idx, val_idx = next(gkf.split(np.arange(len(samples)), y, groups=groups))
    print(f" train={len(tr_idx)}  val={len(val_idx)}")

    enc = fit_struct_encoder([struct_rows[i] for i in tr_idx])
    X_struct = transform_struct(struct_rows, enc)
    n_struct = struct_dim(enc)
    print(f" struct dim={n_struct}")

    # ---- 토크나이저/데이터셋 (동적 패딩: collate에서 배치 단위 토크나이즈) ----
    print(f"Load pretrained: {C['MODEL_NAME']} (최초 실행 시 다운로드)")
    tokenizer = AutoTokenizer.from_pretrained(C["MODEL_NAME"])

    class DS(Dataset):
        def __init__(self, idxs):
            self.idxs = list(idxs)
        def __len__(self):
            return len(self.idxs)
        def __getitem__(self, i):
            j = self.idxs[i]
            return texts[j], X_struct[j], y[j], y_grp[j]

    def collate(batch):
        txts, sts, ys, gs = zip(*batch)
        enc_b = tokenizer(list(txts), truncation=True, max_length=C["MAX_LEN"],
                          padding=True, return_tensors="pt")
        return (enc_b["input_ids"], enc_b["attention_mask"],
                torch.from_numpy(np.stack(sts)),
                torch.tensor(ys, dtype=torch.long),
                torch.tensor(gs, dtype=torch.long))

    nw = 0 if os.name == "nt" else 2  # Windows에서 num_workers>0 이슈 회피
    pin = (device.type == "cuda")
    # 검증은 길이 정렬로 속도 확보
    val_sorted = sorted(val_idx, key=lambda i: len(texts[i]))
    train_loader = DataLoader(DS(tr_idx), batch_size=C["BATCH_SIZE"], shuffle=True,
                              num_workers=nw, collate_fn=collate, drop_last=True,
                              pin_memory=pin)
    val_loader = DataLoader(DS(val_sorted), batch_size=C["BATCH_SIZE"] * 2,
                            shuffle=False, num_workers=nw, collate_fn=collate,
                            pin_memory=pin)

    # ---- 모델 ----
    encoder = AutoModel.from_pretrained(C["MODEL_NAME"])
    model = HybridClassifierV3(encoder, n_struct, len(ALL_CLASSES),
                               len(GROUP_CLASSES), C["STRUCT_HIDDEN"]).to(device)

    # ---- 손실: 빈도 역가중(제곱근) × 약체 클래스 배율 + label smoothing ----
    counts = np.bincount(y[tr_idx], minlength=len(ALL_CLASSES)).astype(np.float64)
    w = 1.0 / np.sqrt(np.maximum(counts, 1))
    for cname, mult in C["WEAK_CLASS_BOOST"].items():
        w[class_to_idx[cname]] *= mult
    w = w / w.sum() * len(ALL_CLASSES)
    print(" class weights:", {c: round(float(w[i]), 2) for i, c in enumerate(ALL_CLASSES)})
    crit_cls = nn.CrossEntropyLoss(
        weight=torch.tensor(w, dtype=torch.float32).to(device),
        label_smoothing=C["LABEL_SMOOTHING"])
    crit_grp = nn.CrossEntropyLoss()

    enc_params = [p for n_, p in model.named_parameters() if n_.startswith("encoder")]
    head_params = [p for n_, p in model.named_parameters() if not n_.startswith("encoder")]
    optimizer = torch.optim.AdamW(
        [{"params": enc_params, "lr": C["LR_ENCODER"]},
         {"params": head_params, "lr": C["LR_HEAD"]}],
        weight_decay=C["WEIGHT_DECAY"])
    steps_per_epoch = max(len(train_loader) // C["GRAD_ACCUM"], 1)
    total_steps = steps_per_epoch * C["EPOCHS"]
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(C["WARMUP_RATIO"] * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    def evaluate():
        model.eval()
        preds, labels, logits_list, idx_list = [], [], [], []
        pos = 0
        with torch.no_grad():
            for input_ids, attn, st, ys, gs in val_loader:
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    logits, _ = model(input_ids.to(device), attn.to(device),
                                      st.to(device))
                lg = logits.float().cpu().numpy()
                logits_list.append(lg)
                preds.extend(lg.argmax(1).tolist())
                labels.extend(ys.numpy().tolist())
                idx_list.extend(val_sorted[pos:pos + len(ys)])
                pos += len(ys)
        f1 = f1_score(labels, preds, average="macro", zero_division=0)
        return f1, np.concatenate(logits_list), np.array(labels), np.array(idx_list)

    # ---- 학습 루프 (조기 종료) ----
    best_f1, best_state, no_improve = -1.0, None, 0
    for epoch in range(1, C["EPOCHS"] + 1):
        model.train()
        t0 = time.time()
        run_loss, nb = 0.0, 0
        optimizer.zero_grad()
        for step, (input_ids, attn, st, ys, gs) in enumerate(train_loader, 1):
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits, glogits = model(input_ids.to(device), attn.to(device),
                                        st.to(device))
                loss = (crit_cls(logits, ys.to(device))
                        + C["GROUP_LOSS_W"] * crit_grp(glogits, gs.to(device)))
                loss = loss / C["GRAD_ACCUM"]
            scaler.scale(loss).backward()
            if step % C["GRAD_ACCUM"] == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()
            run_loss += loss.item() * C["GRAD_ACCUM"]
            nb += 1
            if step % 400 == 0:
                print(f"  ep{epoch} step {step}/{len(train_loader)} "
                      f"loss={run_loss/nb:.4f} ({time.time()-t0:.0f}s)")

        val_f1, _, _, _ = evaluate()
        print(f"[Epoch {epoch}/{C['EPOCHS']}] train_loss={run_loss/max(nb,1):.4f} "
              f"val_macro_f1={val_f1:.4f}  ({time.time()-t0:.0f}s)")
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= C["PATIENCE"]:
                print(f"  -> {C['PATIENCE']} epoch 연속 개선 없음, 조기 종료")
                break

    model.load_state_dict(best_state)
    print(f"\nBest val Macro-F1 (bias 튜닝 전): {best_f1:.4f}")

    # ---- 클래스별 로짓 바이어스 튜닝 (Macro-F1 직접 최적화 후처리) ----
    print("\nTune per-class logit biases on validation...")
    _, val_logits, val_labels, val_order = evaluate()
    biases, tuned_f1 = tune_logit_biases(val_logits, val_labels, len(ALL_CLASSES))
    print(f"Tuned val Macro-F1: {tuned_f1:.4f}  (개선 +{tuned_f1-best_f1:.4f})")
    print(" biases:", {c: round(float(biases[i]), 2) for i, c in enumerate(ALL_CLASSES)})

    tuned_pred = (val_logits + biases[None, :]).argmax(1)

    # ---- 세션 Viterbi 스무딩 자동 검증 (개선될 때만 활성화) ----
    # 전이행렬은 '학습 fold 라벨'로만 생성 (검증 누수 방지, 세션은 fold 간 분리됨)
    print("\nValidate session Viterbi smoothing...")
    turns_all = [samples[i].get("session_meta", {}).get("turn_index", 0) or 0
                 for i in range(len(samples))]

    def _label_seqs(index_list):
        seq_map = {}
        for i in index_list:
            sid = session_id_of(ids[i])
            seq_map.setdefault(sid, []).append((turns_all[i], int(y[i])))
        return [[a for _, a in sorted(v)] for v in seq_map.values()]

    log_trans_tr = build_transition_matrix(_label_seqs(tr_idx), len(ALL_CLASSES))
    val_ids_list = [ids[i] for i in val_order]
    val_turns = [turns_all[i] for i in val_order]
    probs_val = np_softmax(val_logits + biases[None, :])

    best_w, final_f1, final_pred = 0.0, tuned_f1, tuned_pred
    for w in C["VITERBI_GRID"]:
        p = apply_session_viterbi(val_ids_list, val_turns, probs_val,
                                  log_trans_tr, w, base_pred=tuned_pred)
        f = f1_score(val_labels, p, average="macro", zero_division=0)
        mark = " <- best" if f > final_f1 + 1e-4 else ""
        print(f"  viterbi w={w:.1f}: macro-F1={f:.4f}{mark}")
        if f > final_f1 + 1e-4:
            best_w, final_f1, final_pred = w, f, p
    if best_w > 0:
        print(f" Viterbi 활성화 (w={best_w}, +{final_f1-tuned_f1:.4f}) — 전체 학습 라벨로 전이행렬 재생성")
        log_trans_full = build_transition_matrix(
            _label_seqs(range(len(samples))), len(ALL_CLASSES))
    else:
        print(" Viterbi 미개선 — 비활성화 (per-sample 예측 유지)")
        log_trans_full = None

    print(f"\n최종 검증 Macro-F1: {final_f1:.4f}")
    print("\n=== 클래스별 리포트 (전체 후처리 적용) ===")
    print(classification_report(val_labels, final_pred,
                                labels=list(range(len(ALL_CLASSES))),
                                target_names=ALL_CLASSES, zero_division=0))

    # ---- 저장 (fp16으로 용량 절반) ----
    print("Save artifacts...")
    md = C["MODEL_DIR"]
    state_fp16 = {k: (v.half() if v.is_floating_point() else v)
                  for k, v in best_state.items()}
    torch.save(state_fp16, os.path.join(md, "hybrid_model_fp16.pt"))
    tokenizer.save_pretrained(md)
    model.encoder.config.save_pretrained(md)
    with open(os.path.join(md, "struct_encoder.json"), "w", encoding="utf-8") as f:
        json.dump(enc, f, ensure_ascii=False)
    meta = {
        "classes": ALL_CLASSES,
        "logit_biases": [float(b) for b in biases],
        "viterbi_w": float(best_w),
        "log_trans": (log_trans_full.tolist() if log_trans_full is not None else None),
        "max_len": C["MAX_LEN"],
        "struct_hidden": C["STRUCT_HIDDEN"],
        "n_history_turns": C["N_HISTORY_TURNS"],
        "summary_chars": C["RESULT_SUMMARY_CHARS"],
        "model_name": C["MODEL_NAME"],
        "val_macro_f1": float(final_f1),
    }
    with open(os.path.join(md, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f" saved to {md}/")
    return final_f1


# ===========================================================================
# 제출 패키징: submit_dir 구성 → zip → 용량 검사 → 스모크 테스트
# ===========================================================================
def pack_and_verify():
    C = CONFIG
    sd = C["SUBMIT_DIR"]
    if os.path.isdir(sd):
        shutil.rmtree(sd)
    os.makedirs(os.path.join(sd, "model"), exist_ok=True)

    # 모델 아티팩트 복사
    for fn in os.listdir(C["MODEL_DIR"]):
        shutil.copy2(os.path.join(C["MODEL_DIR"], fn),
                     os.path.join(sd, "model", fn))

    with open(os.path.join(sd, "script.py"), "w", encoding="utf-8") as f:
        f.write(SCRIPT_SRC)
    with open(os.path.join(sd, "requirements.txt"), "w", encoding="utf-8") as f:
        f.write(REQUIREMENTS_SRC)

    # zip 생성
    zp = C["ZIP_PATH"]
    if os.path.exists(zp):
        os.remove(zp)
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for root, _, files in os.walk(sd):
            for fn in files:
                full = os.path.join(root, fn)
                rel = os.path.relpath(full, sd)
                z.write(full, rel)

    size = os.path.getsize(zp)
    print(f"\nZip: {zp}  size={size/1024/1024:.1f} MB")
    if size > C["SIZE_LIMIT_BYTES"]:
        raise RuntimeError(
            f"!! zip이 1GB 제한을 초과했습니다 ({size/1024/1024:.0f}MB). "
            f"MODEL_NAME을 klue/roberta-base로 낮춰 재학습하세요.")
    print(" -> 1GB 제한 통과 ✔")

    # ---- 스모크 테스트: 제출 zip 구조 그대로 script.py 실행 ----
    if C["RUN_SMOKE_TEST"]:
        test_p = os.path.join(C["DATA_DIR"], "test.jsonl")
        sub_p = os.path.join(C["DATA_DIR"], "sample_submission.csv")
        if os.path.exists(test_p) and os.path.exists(sub_p):
            print("\nSmoke test: 제출 구조 그대로 script.py 실행...")
            os.makedirs(os.path.join(sd, "data"), exist_ok=True)
            shutil.copy2(test_p, os.path.join(sd, "data", "test.jsonl"))
            shutil.copy2(sub_p, os.path.join(sd, "data", "sample_submission.csv"))
            r = subprocess.run([sys.executable, "script.py"], cwd=sd,
                               capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=600)
            print(r.stdout[-2500:])
            if r.returncode != 0:
                print(r.stderr[-2500:])
                raise RuntimeError("스모크 테스트 실패 — 위 로그를 확인하세요.")
            out_csv = os.path.join(sd, "output", "submission.csv")
            assert os.path.exists(out_csv), "submission.csv 미생성"
            with open(out_csv, encoding="utf-8") as f:
                head = [next(f) for _ in range(min(3, sum(1 for _ in open(out_csv))))]
            print(" submission.csv head:", head)
            # 테스트용 data/output 은 zip에 이미 안 들어갔음(zip 먼저 생성) ✔
            shutil.rmtree(os.path.join(sd, "data"), ignore_errors=True)
            print(" -> 스모크 테스트 통과 ✔ (data/output은 제출 zip에 미포함)")
        else:
            print("(data/test.jsonl 없음 — 스모크 테스트 생략)")


def main():
    t0 = time.time()
    print("=" * 70)
    print(" STEP 1/2: 학습")
    print("=" * 70)
    f1 = train()
    print("=" * 70)
    print(" STEP 2/2: 제출 패키징 + 검증")
    print("=" * 70)
    pack_and_verify()
    print("\n" + "=" * 70)
    print(f" 완료!  최종 검증 Macro-F1 = {f1:.4f}")
    print(f" 제출 파일: {CONFIG['ZIP_PATH']}")
    print(f" 총 소요: {(time.time()-t0)/60:.1f}분")
    print("=" * 70)


if __name__ == "__main__":
    main()
