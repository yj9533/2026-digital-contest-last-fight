# -*- coding: utf-8 -*-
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
