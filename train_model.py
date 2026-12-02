"""
Model Training & Evaluation Script:
Trains the Resume Quality Classifier (Calibrated LogReg + Calibrated RF on de-templated depth features),
learns OOF-optimal ensemble weights cleanly inside training folds, and extracts Dual Benchmark Centroids:
1. Campus / Student Benchmark Centroid (校招高分基准中心)
2. Social / Experienced Benchmark Centroid (社招工程高分基准中心)
Saves model bundle to app/models/quality_model.joblib.
"""
import os
import json
import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score, roc_auc_score, brier_score_loss

from app.scorer.ml_model import extract_structural_features, jieba_tokenize, optimize_ensemble_weights


def _build_calibrated_pair(X_text, X_struct, y, cv_splits: int = 5):
    """Fit calibrated TF-IDF LogisticRegression and calibrated RandomForest structural classifiers."""
    min_cls = int(min((y == 1).sum(), (y == 0).sum()))
    n_cv = max(2, min(cv_splits, min_cls))

    base_text = LogisticRegression(C=1.0, max_iter=500, class_weight="balanced")
    text_clf = CalibratedClassifierCV(base_text, method="sigmoid", cv=n_cv)
    text_clf.fit(X_text, y)

    base_struct = RandomForestClassifier(
        n_estimators=100, random_state=42, max_depth=5, min_samples_leaf=2, class_weight="balanced"
    )
    struct_clf = CalibratedClassifierCV(base_struct, method="sigmoid", cv=n_cv)
    struct_clf.fit(X_struct, y)
    return text_clf, struct_clf


def _fit_with_oof_weights(texts_tr, X_struct_tr, y_tr, n_inner_splits: int = 5):
    """Learn OOF ensemble weights strictly inside training split, then fit dual classifiers on full split."""
    min_cls = int(min((y_tr == 1).sum(), (y_tr == 0).sum()))
    splits = max(2, min(n_inner_splits, min_cls))
    skf = StratifiedKFold(n_splits=splits, shuffle=True, random_state=42)

    oof_text = np.zeros(len(texts_tr), dtype=float)
    oof_struct = np.zeros(len(texts_tr), dtype=float)

    for tr_i, va_i in skf.split(texts_tr, y_tr):
        f_vec = TfidfVectorizer(tokenizer=jieba_tokenize, token_pattern=None, min_df=1, max_features=1500, sublinear_tf=True)
        X_f_tr = f_vec.fit_transform([texts_tr[i] for i in tr_i])
        X_f_va = f_vec.transform([texts_tr[i] for i in va_i])

        f_text_clf, f_struct_clf = _build_calibrated_pair(X_f_tr, X_struct_tr[tr_i], y_tr[tr_i], cv_splits=3)
        oof_text[va_i] = f_text_clf.predict_proba(X_f_va)[:, 1]
        oof_struct[va_i] = f_struct_clf.predict_proba(X_struct_tr[va_i])[:, 1]

    weights = optimize_ensemble_weights(oof_text, oof_struct, y_tr)

    vec = TfidfVectorizer(tokenizer=jieba_tokenize, token_pattern=None, min_df=1, max_features=1500, sublinear_tf=True)
    X_full_text = vec.fit_transform(texts_tr)
    text_clf, struct_clf = _build_calibrated_pair(X_full_text, X_struct_tr, y_tr, cv_splits=5)
    return vec, X_full_text, text_clf, struct_clf, weights


def train():
    corpus_path = os.path.join("data", "resumes_corpus.json")
    if not os.path.exists(corpus_path):
        from data.expand_dataset import build_expanded_corpus
        build_expanded_corpus()

    with open(corpus_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    all_samples = data["positive"] + data["negative"]
    texts = [s["text"] for s in all_samples]
    labels = np.array([s["label"] for s in all_samples])
    pos_stu = sum(1 for s in data["positive"] if s.get("is_student", False))
    neg_stu = sum(1 for s in data["negative"] if s.get("is_student", False))

    print(
        f"Loaded {len(texts)} samples (Positive: {len(data['positive'])} [student={pos_stu}], "
        f"Negative: {len(data['negative'])} [student={neg_stu}])..."
    )

    X_struct = np.array([extract_structural_features(t) for t in texts])

    # 1.2 Strict 80/20 Stratified Hold-out Test (zero leakage: weights & models learned inside tr_idx only)
    idx_all = np.arange(len(texts))
    tr_idx, te_idx = train_test_split(idx_all, test_size=0.20, stratify=labels, random_state=42)
    ho_vec, _, ho_text_clf, ho_struct_clf, ho_weights = _fit_with_oof_weights(
        [texts[i] for i in tr_idx], X_struct[tr_idx], labels[tr_idx], n_inner_splits=5
    )
    X_ho_te = ho_vec.transform([texts[i] for i in te_idx])
    ho_p_text = ho_text_clf.predict_proba(X_ho_te)[:, 1]
    ho_p_struct = ho_struct_clf.predict_proba(X_struct[te_idx])[:, 1]
    ho_probs_fixed = 0.5 * ho_p_text + 0.5 * ho_p_struct
    ho_probs = ho_weights["text"] * ho_p_text + ho_weights["struct"] * ho_p_struct
    ho_preds = (ho_probs >= 0.5).astype(int)

    holdout_acc = float(accuracy_score(labels[te_idx], ho_preds))
    holdout_f1 = float(f1_score(labels[te_idx], ho_preds))
    holdout_auc = float(roc_auc_score(labels[te_idx], ho_probs))
    holdout_brier = float(brier_score_loss(labels[te_idx], ho_probs))
    holdout_brier_fixed = float(brier_score_loss(labels[te_idx], ho_probs_fixed))

    # 1.5 Outer Stratified 5-Fold Cross Validation (zero leakage)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = np.zeros(len(texts), dtype=float)
    oof_probs_fixed = np.zeros(len(texts), dtype=float)
    for train_idx, val_idx in skf.split(texts, labels):
        f_vec, _, f_text_clf, f_struct_clf, f_weights = _fit_with_oof_weights(
            [texts[i] for i in train_idx], X_struct[train_idx], labels[train_idx], n_inner_splits=3
        )
        X_va_text = f_vec.transform([texts[i] for i in val_idx])
        p_text = f_text_clf.predict_proba(X_va_text)[:, 1]
        p_struct = f_struct_clf.predict_proba(X_struct[val_idx])[:, 1]
        oof_probs_fixed[val_idx] = 0.5 * p_text + 0.5 * p_struct
        oof_probs[val_idx] = f_weights["text"] * p_text + f_weights["struct"] * p_struct

    oof_preds = (oof_probs >= 0.5).astype(int)
    cv_acc = float(accuracy_score(labels, oof_preds))
    cv_f1 = float(f1_score(labels, oof_preds))
    cv_auc = float(roc_auc_score(labels, oof_probs))
    cv_brier = float(brier_score_loss(labels, oof_probs))
    cv_brier_fixed = float(brier_score_loss(labels, oof_probs_fixed))

    # 2. Production Fit with OOF-Optimal Ensemble Weights + Interpretable Linear Coefficients
    vectorizer, X_tfidf, text_clf, struct_clf, ensemble_weights = _fit_with_oof_weights(
        texts, X_struct, labels, n_inner_splits=5
    )
    raw_text_clf = LogisticRegression(C=1.0, max_iter=500, class_weight="balanced")
    raw_text_clf.fit(X_tfidf, labels)

    # 4. Compute Positive Benchmark Centroids
    pos_indices = [i for i, s in enumerate(all_samples) if s["label"] == 1]
    pos_vectors = X_tfidf[pos_indices].toarray()
    pos_centroid = np.mean(pos_vectors, axis=0, keepdims=True)
    pos_centroid = pos_centroid / (np.linalg.norm(pos_centroid) + 1e-9)

    campus_indices = [i for i, s in enumerate(all_samples) if s.get("label") == 1 and s.get("is_student", False)]
    if campus_indices:
        campus_vectors = X_tfidf[campus_indices].toarray()
        campus_centroid = np.mean(campus_vectors, axis=0, keepdims=True)
        campus_centroid = campus_centroid / (np.linalg.norm(campus_centroid) + 1e-9)
    else:
        campus_centroid = pos_centroid

    social_indices = [i for i, s in enumerate(all_samples) if s.get("label") == 1 and not s.get("is_student", False)]
    if social_indices:
        social_vectors = X_tfidf[social_indices].toarray()
        social_centroid = np.mean(social_vectors, axis=0, keepdims=True)
        social_centroid = social_centroid / (np.linalg.norm(social_centroid) + 1e-9)
    else:
        social_centroid = pos_centroid

    # 5. Evaluate Metrics
    pred_text_probs = text_clf.predict_proba(X_tfidf)[:, 1]
    pred_struct_probs = struct_clf.predict_proba(X_struct)[:, 1]
    ensemble_probs = ensemble_weights["text"] * pred_text_probs + ensemble_weights["struct"] * pred_struct_probs
    ensemble_preds = (ensemble_probs >= 0.5).astype(int)

    acc = accuracy_score(labels, ensemble_preds)
    print("\n" + "="*68)
    print(f"📊 模型训练完成（去模板化特征 + 概率校准 + OOF 自适应权重 {ensemble_weights}）！")
    print(f"   80/20 留出测试集 (n={len(te_idx)}, w={ho_weights}) -> Acc: {holdout_acc * 100:.2f}% | F1: {holdout_f1 * 100:.2f}% | AUC: {holdout_auc * 100:.2f}% | Brier: {holdout_brier:.4f} (固定50/50={holdout_brier_fixed:.4f})")
    print(f"   5折交叉验证 (n={len(texts)})                    -> CV Acc: {cv_acc * 100:.2f}% | CV F1: {cv_f1 * 100:.2f}% | CV AUC: {cv_auc * 100:.2f}% | Brier: {cv_brier:.4f} (固定50/50={cv_brier_fixed:.4f})")
    print(f"   全量训练集拟合准确率                            -> Train Acc: {acc * 100:.2f}%")
    print("="*68)
    print("【5折交叉验证 Out-Of-Fold 评估报告】")
    print(classification_report(labels, oof_preds, target_names=["缺陷/待优化", "优质/通关级"]))

    vocab = np.array(vectorizer.get_feature_names_out())
    coefs = raw_text_clf.coef_[0]
    top_pos_idx = np.argsort(coefs)[::-1][:15]
    top_neg_idx = np.argsort(coefs)[:12]

    print("🌟 显著正向贡献高分词汇：")
    print(", ".join([f"{vocab[i]}(+{coefs[i]:.2f})" for i in top_pos_idx]))

    print("\n⚠️ 显著负向贡献缺陷词汇：")
    print(", ".join([f"{vocab[i]}({coefs[i]:.2f})" for i in top_neg_idx]))

    # 7. Save Model Bundle
    model_bundle = {
        "vectorizer": vectorizer,
        "text_clf": text_clf,
        "struct_clf": struct_clf,
        "ensemble_weights": ensemble_weights,
        "pos_centroid": pos_centroid,
        "campus_centroid": campus_centroid,
        "social_centroid": social_centroid,
        "vocab": vocab.tolist(),
        "coefs": coefs.tolist(),
        "metrics": {
            "sample_count": len(texts),
            "positive_count": len(data["positive"]),
            "negative_count": len(data["negative"]),
            "positive_student_count": pos_stu,
            "negative_student_count": neg_stu,
            "ensemble_weights": ensemble_weights,
            "cv_accuracy": round(cv_acc * 100, 1),
            "cv_f1": round(cv_f1 * 100, 1),
            "cv_auc": round(cv_auc * 100, 1),
            "cv_brier": round(cv_brier, 4),
            "holdout_acc": round(holdout_acc * 100, 1),
            "holdout_f1": round(holdout_f1 * 100, 1),
            "holdout_auc": round(holdout_auc * 100, 1),
            "holdout_brier": round(holdout_brier, 4),
            "holdout_test_n": int(len(te_idx))
        }
    }
    os.makedirs(os.path.join("app", "models"), exist_ok=True)
    out_model_file = os.path.join("app", "models", "quality_model.joblib")
    joblib.dump(model_bundle, out_model_file)
    print(f"\n✅ 双基准模型已持久化存储至: {out_model_file}\n")


if __name__ == "__main__":
    train()
