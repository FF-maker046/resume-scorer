"""
Model Training & Evaluation Script:
Trains the Resume Quality Classifier and extracts Dual Benchmark Centroids:
1. Campus / Student Benchmark Centroid (校招高分基准中心)
2. Social / Experienced Benchmark Centroid (社招工程高分基准中心)
Saves model bundle to app/models/quality_model.joblib.
"""
import os
import json
import re
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, accuracy_score, f1_score
from sklearn.metrics.pairwise import cosine_similarity
import jieba

from app.scorer.rules import (
    evaluate_contact,
    evaluate_sections,
    evaluate_quantification,
    extract_skills,
    evaluate_readability_and_length
)
from app.scorer.ml_model import jieba_tokenize


def extract_structural_features(text: str) -> np.ndarray:
    """Extract handcrafted numerical features for quality classification."""
    contact = evaluate_contact(text)
    sections = evaluate_sections(text)
    quant = evaluate_quantification(text)
    skills = extract_skills(text)
    readability = evaluate_readability_and_length(text)

    features = [
        contact["score"] / 100.0,
        sections["score"] / 100.0,
        min(1.0, quant["quant_count"] / 5.0),
        min(1.0, quant["action_count"] / 6.0),
        min(1.0, quant["star_count"] / 3.0),
        min(1.0, skills["total_count"] / 10.0),
        min(1.0, readability["char_count"] / 1500.0),
        readability["score"] / 100.0
    ]
    return np.array(features, dtype=float)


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

    print(f"Loaded {len(texts)} samples (Positive: {len(data['positive'])}, Negative: {len(data['negative'])})...")

    # 1. TF-IDF Text Vectorizer & Regularized Classifier
    vectorizer = TfidfVectorizer(
        tokenizer=jieba_tokenize,
        token_pattern=None,
        min_df=1,
        max_features=1500,
        sublinear_tf=True
    )
    X_tfidf = vectorizer.fit_transform(texts)
    X_struct = np.array([extract_structural_features(t) for t in texts])

    # 1.5 Stratified 5-Fold Cross Validation (Honest Out-Of-Fold Generalization)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = np.zeros(len(texts), dtype=float)
    for train_idx, val_idx in skf.split(texts, labels):
        fold_vec = TfidfVectorizer(
            tokenizer=jieba_tokenize,
            token_pattern=None,
            min_df=1,
            max_features=1500,
            sublinear_tf=True
        )
        X_tr_text = fold_vec.fit_transform([texts[i] for i in train_idx])
        X_va_text = fold_vec.transform([texts[i] for i in val_idx])

        fold_text_clf = LogisticRegression(C=1.2, max_iter=400)
        fold_text_clf.fit(X_tr_text, labels[train_idx])

        fold_struct_clf = RandomForestClassifier(
            n_estimators=60, random_state=42, max_depth=5, min_samples_leaf=2
        )
        fold_struct_clf.fit(X_struct[train_idx], labels[train_idx])

        p_text = fold_text_clf.predict_proba(X_va_text)[:, 1]
        p_struct = fold_struct_clf.predict_proba(X_struct[val_idx])[:, 1]
        oof_probs[val_idx] = 0.5 * p_text + 0.5 * p_struct

    oof_preds = (oof_probs >= 0.5).astype(int)
    cv_acc = float(accuracy_score(labels, oof_preds))
    cv_f1 = float(f1_score(labels, oof_preds))

    # 2. Full Fit Classifiers for Production Inference
    text_clf = LogisticRegression(C=1.2, max_iter=400)
    text_clf.fit(X_tfidf, labels)

    # 3. Structural Feature Classifier (Random Forest)
    struct_clf = RandomForestClassifier(
        n_estimators=60, random_state=42, max_depth=5, min_samples_leaf=2
    )
    struct_clf.fit(X_struct, labels)

    # 4. Compute Positive Benchmark Centroids
    # A. Global Positive Centroid
    pos_indices = [i for i, s in enumerate(all_samples) if s["label"] == 1]
    pos_vectors = X_tfidf[pos_indices].toarray()
    pos_centroid = np.mean(pos_vectors, axis=0, keepdims=True)
    pos_centroid = pos_centroid / (np.linalg.norm(pos_centroid) + 1e-9)

    # B. Campus / Student Benchmark Centroid (校招高分基准中心)
    campus_indices = [i for i, s in enumerate(all_samples) if s.get("label") == 1 and s.get("is_student", False)]
    if campus_indices:
        campus_vectors = X_tfidf[campus_indices].toarray()
        campus_centroid = np.mean(campus_vectors, axis=0, keepdims=True)
        campus_centroid = campus_centroid / (np.linalg.norm(campus_centroid) + 1e-9)
    else:
        campus_centroid = pos_centroid

    # C. Social / Experienced Benchmark Centroid (社招工程高分基准中心)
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
    ensemble_probs = 0.5 * pred_text_probs + 0.5 * pred_struct_probs
    ensemble_preds = (ensemble_probs >= 0.5).astype(int)

    acc = accuracy_score(labels, ensemble_preds)
    print("\n" + "="*55)
    print(f"📊 模型训练完成！5折交叉验证准确率 (CV Accuracy): {cv_acc * 100:.2f}% | CV F1: {cv_f1 * 100:.2f}%")
    print(f"   全量训练集拟合准确率 (Train Accuracy): {acc * 100:.2f}%")
    print("="*55)
    print("【5折交叉验证 Out-Of-Fold 评估报告】")
    print(classification_report(labels, oof_preds, target_names=["缺陷/待优化", "优质/通关级"]))

    # 6. Feature Importance / Vocabulary weights
    vocab = np.array(vectorizer.get_feature_names_out())
    coefs = text_clf.coef_[0]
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
        "pos_centroid": pos_centroid,
        "campus_centroid": campus_centroid,
        "social_centroid": social_centroid,
        "vocab": vocab.tolist(),
        "coefs": coefs.tolist(),
        "metrics": {
            "sample_count": len(texts),
            "positive_count": len(data["positive"]),
            "negative_count": len(data["negative"]),
            "cv_accuracy": round(cv_acc * 100, 1),
            "cv_f1": round(cv_f1 * 100, 1)
        }
    }
    os.makedirs(os.path.join("app", "models"), exist_ok=True)
    out_model_file = os.path.join("app", "models", "quality_model.joblib")
    joblib.dump(model_bundle, out_model_file)
    print(f"\n✅ 双基准模型已持久化存储至: {out_model_file}\n")


if __name__ == "__main__":
    train()
