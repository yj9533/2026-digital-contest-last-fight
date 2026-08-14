# -*- coding: utf-8 -*-
"""
train_stage1_lgbm.py — [단계 1] 1차 학습 (LightGBM 빠른 검증, CPU)

목적:
  * 2차(RoBERTa, 수 시간)에 들어가기 전에 데이터 로드 → 피처 생성 → 학습 →
    검증까지 전체 파이프라인이 오류 없이 도는지 20~40분 안에 확인
  * 강화된 피처(history 직렬화 텍스트 + 정형 119차원)의 베이스라인 점수 확보
    (기존 LightGBM 1차의 0.6723과 비교 가능)
  * 2차와 100% 동일한 common_v2 피처를 사용 → 여기서 통과하면 2차 피처도 안전

산출물:
  ./model_stage1/lgbm_stage1.pkl (참고용) + 콘솔에 Macro-F1/클래스별 리포트

실행:  python train_stage1_lgbm.py
빠른 동작 확인만 원하면:  set STAGE1_FAST=1 && python train_stage1_lgbm.py
  (샘플 12,000건 + 트리 축소로 2~4분 내 완주 — 점수는 참고 불가)
"""
import csv
import json
import os
import sys
import time

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

DATA_DIR = "./data"
OUT_DIR = "./model_stage1"
FAST = os.environ.get("STAGE1_FAST") == "1"


def session_id_of(sample_id):
    return sample_id.rsplit("-step_", 1)[0]


def main():
    t0 = time.time()
    import numpy as np
    from scipy import sparse
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import f1_score, classification_report, confusion_matrix
    import lightgbm as lgb
    import joblib

    # 2차와 동일한 공용 모듈을 train_and_pack에서 받아와 사용 (피처 완전 일치)
    import train_and_pack as tp
    with open("common_v2.py", "w", encoding="utf-8") as f:
        f.write(tp.COMMON_SRC)
    sys.path.insert(0, os.getcwd())
    import importlib
    import common_v2
    importlib.reload(common_v2)
    from common_v2 import (ALL_CLASSES, build_rich_text, build_struct_features,
                           fit_struct_encoder, transform_struct, load_jsonl)

    print("=" * 62)
    print(" [1차 학습] LightGBM 빠른 검증" + ("  (FAST 모드)" if FAST else ""))
    print("=" * 62)

    print("Load data...")
    samples = load_jsonl(os.path.join(DATA_DIR, "train.jsonl"))
    labels_map = {r["id"]: r["action"] for r in csv.DictReader(
        open(os.path.join(DATA_DIR, "train_labels.csv"), encoding="utf-8"))}
    if FAST:
        samples = samples[:12000]
    ids = [s["id"] for s in samples]
    y_str = np.array([labels_map[i] for i in ids])
    cls_idx = {c: i for i, c in enumerate(ALL_CLASSES)}
    y = np.array([cls_idx[a] for a in y_str])
    groups = [session_id_of(i) for i in ids]
    print(f" samples={len(samples)}")

    print("Build features (2차와 동일한 common_v2 사용)...")
    texts = [build_rich_text(s, tp.CONFIG["N_HISTORY_TURNS"],
                             tp.CONFIG["RESULT_SUMMARY_CHARS"]) for s in samples]
    rows = [build_struct_features(s) for s in samples]

    gkf = GroupKFold(n_splits=5)
    tr_idx, val_idx = next(gkf.split(np.arange(len(samples)), y, groups=groups))
    print(f" train={len(tr_idx)}  val={len(val_idx)}")

    enc = fit_struct_encoder([rows[i] for i in tr_idx])
    X_struct = transform_struct(rows, enc)

    print("TF-IDF vectorize...")
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=3,
                            max_features=8000 if FAST else 40000,
                            sublinear_tf=True, lowercase=True)
    Xt_tr = tfidf.fit_transform([texts[i] for i in tr_idx])
    Xt_val = tfidf.transform([texts[i] for i in val_idx])
    X_tr = sparse.hstack([Xt_tr, sparse.csr_matrix(X_struct[tr_idx])]).tocsr()
    X_val = sparse.hstack([Xt_val, sparse.csr_matrix(X_struct[val_idx])]).tocsr()
    print(f" X_tr={X_tr.shape}")

    print("Train LightGBM...")
    clf = lgb.LGBMClassifier(
        objective="multiclass", num_class=len(ALL_CLASSES),
        n_estimators=150 if FAST else 800,
        learning_rate=0.08 if FAST else 0.06,
        num_leaves=63, class_weight="balanced",
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        random_state=42, n_jobs=-1, verbosity=-1)
    clf.fit(X_tr, y[tr_idx],
            eval_set=[(X_val, y[val_idx])],
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)])

    pred = clf.predict(X_val)
    f1 = f1_score(y[val_idx], pred, average="macro", zero_division=0)
    print("\n" + "*" * 62)
    print(f" 1차(LGBM) Validation Macro-F1 = {f1:.4f}"
          + ("   ※ FAST 모드 — 점수 참고 불가" if FAST else "   (기존 1차 0.6723 대비)"))
    print("*" * 62)
    print(classification_report(y[val_idx], pred,
                                labels=list(range(len(ALL_CLASSES))),
                                target_names=ALL_CLASSES, zero_division=0))

    print("=== 상위 오분류 쌍 (실제 -> 예측) ===")
    cm = confusion_matrix(y[val_idx], pred, labels=list(range(len(ALL_CLASSES))))
    pairs = sorted(((cm[i][j], ALL_CLASSES[i], ALL_CLASSES[j])
                    for i in range(len(ALL_CLASSES))
                    for j in range(len(ALL_CLASSES)) if i != j and cm[i][j] > 0),
                   reverse=True)
    for cnt, a, p in pairs[:15]:
        print(f"  {a:18s} -> {p:18s} {cnt}건")

    os.makedirs(OUT_DIR, exist_ok=True)
    joblib.dump({"tfidf": tfidf, "struct_enc": enc, "clf": clf,
                 "classes": ALL_CLASSES},
                os.path.join(OUT_DIR, "lgbm_stage1.pkl"), compress=3)
    print(f"\nSaved (참고용): {OUT_DIR}/lgbm_stage1.pkl")
    print(f"1차 학습 총 소요: {(time.time()-t0)/60:.1f}분")
    print("→ 파이프라인 정상. 이제 2차(train_and_pack.py)를 진행하세요.")


if __name__ == "__main__":
    main()
