"""
Strict Train / Test Evaluation on 3 Completely Unseen Public Resume Benchmarks:
Exp 1: Meghdad-DTU/Resume_classification (Official Train=1,738 -> Official Test=497, 24 classes)
       Evaluates RoleClassifier-style TF-IDF + LogReg, Calibrated LogReg, and Calibrated LinearSVC.
Exp 2: netsol/resume-score-details (Strict 80/20 stratified Train/Test)
       A) Unsupervised JDMatcher zero-shot evaluation on Test split
       B) Dual-branch Calibrated ensemble (Text + JD-Resume Interaction) vs official match & macro/micro score.
Exp 3: SantoshDN/ai-resume-screening-dataset (Strict 80/20 stratified Train=800 -> Test=200)
       Predicts Recruiter Decision (Hire vs Reject) WITHOUT using AI Score as input (zero label leakage),
       and measures correlation between predicted probability and held-out AI Score (0-100).

All vectorizers and classifiers are fit ONLY on training splits. Does NOT modify any production model or corpus.
"""
import json
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.svm import LinearSVC

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from app.scorer.ml_model import JDMatcher, normalize_tech_terms, optimize_ensemble_weights
from app.scorer.rules import extract_skills

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))


def spearman_corr(x, y):
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)

    def _rank(a):
        order = np.argsort(a, kind="mergesort")
        ranks = np.empty(len(a), dtype=float)
        sorted_a = a[order]
        i = 0
        while i < len(a):
            j = i + 1
            while j < len(a) and sorted_a[j] == sorted_a[i]:
                j += 1
            avg_rank = 0.5 * (i + j - 1) + 1.0
            ranks[order[i:j]] = avg_rank
            i = j
        return ranks

    rx = _rank(x_arr)
    ry = _rank(y_arr)
    rx_c = rx - rx.mean()
    ry_c = ry - ry.mean()
    denom = np.sqrt(np.sum(rx_c ** 2) * np.sum(ry_c ** 2))
    return float(np.sum(rx_c * ry_c) / denom) if denom > 0 else 0.0


def _topk_accuracy(probs, classes, y_true, k=3):
    topk_idx = np.argsort(probs, axis=1)[:, ::-1][:, :k]
    hits = 0
    for i, label in enumerate(y_true):
        if label in classes[topk_idx[i]]:
            hits += 1
    return hits / max(1, len(y_true))


def eval_exp1_resume_classification(bundle):
    print("\n" + "=" * 72)
    print("实验 1（全新数据集）：Meghdad-DTU/Resume_classification (官方划分 24 类岗位识别)")
    print("=" * 72)
    tr_rows = bundle["train"]
    te_rows = bundle["test"]
    X_tr_txt = [r["text"] for r in tr_rows]
    y_tr = np.array([r["category"] for r in tr_rows])
    X_te_txt = [r["text"] for r in te_rows]
    y_te = np.array([r["category"] for r in te_rows])

    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=8000, sublinear_tf=True)
    X_tr = vec.fit_transform(X_tr_txt)
    X_te = vec.transform(X_te_txt)

    models = {
        "role_clf_logreg": LogisticRegression(C=2.0, max_iter=500, class_weight="balanced"),
        "calibrated_logreg": CalibratedClassifierCV(
            LogisticRegression(C=2.0, max_iter=500, class_weight="balanced"), method="sigmoid", cv=5
        ),
        "calibrated_linearsvc": CalibratedClassifierCV(
            LinearSVC(C=1.0, class_weight="balanced"), method="sigmoid", cv=5
        ),
    }

    results = {"train_n": len(tr_rows), "test_n": len(te_rows), "num_classes": len(set(y_tr)), "models": {}}
    best_name, best_preds = None, None
    best_acc = -1.0

    for name, clf in models.items():
        clf.fit(X_tr, y_tr)
        preds = clf.predict(X_te)
        probs = clf.predict_proba(X_te)
        top1 = round(float(accuracy_score(y_te, preds)) * 100, 2)
        top3 = round(float(_topk_accuracy(probs, clf.classes_, y_te, k=3)) * 100, 2)
        macro_f1 = round(float(f1_score(y_te, preds, average="macro")) * 100, 2)
        weighted_f1 = round(float(f1_score(y_te, preds, average="weighted")) * 100, 2)
        results["models"][name] = {
            "top1_acc": top1,
            "top3_acc": top3,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
        }
        print(f"  {name:22s} | Top-1={top1:5.2f}% | Top-3={top3:5.2f}% | Macro-F1={macro_f1:5.2f}% | Weighted-F1={weighted_f1:5.2f}%")
        if top1 > best_acc:
            best_acc = top1
            best_name = name
            best_preds = preds

    # Per-class F1 breakdown on best model
    labels_sorted = sorted(list(set(y_te)))
    per_cls = f1_score(y_te, best_preds, labels=labels_sorted, average=None, zero_division=0)
    cls_scores = sorted(
        [(lbl, round(float(sc) * 100, 1)) for lbl, sc in zip(labels_sorted, per_cls)],
        key=lambda x: x[1],
        reverse=True,
    )
    results["best_model"] = best_name
    results["top5_classes"] = cls_scores[:5]
    results["bottom5_classes"] = cls_scores[-5:]
    print(f"  最佳模型 ({best_name}) 类别 Top-5 F1: {cls_scores[:5]}")
    print(f"  最佳模型 ({best_name}) 类别 Bottom-5 F1: {cls_scores[-5:]}")
    return results


def _extract_netsol_interaction_feats(rows, word_vec=None, char_vec=None):
    resumes = [normalize_tech_terms(r["resume"]) for r in rows]
    jds = [normalize_tech_terms(r["jd"]) for r in rows]

    if word_vec is None:
        word_vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=6000, sublinear_tf=True)
        word_vec.fit(resumes + jds)
    if char_vec is None:
        char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=6000, sublinear_tf=True)
        char_vec.fit([s.lower() for s in resumes + jds])

    Rw = word_vec.transform(resumes)
    Jw = word_vec.transform(jds)
    cos_w = np.asarray(Rw.multiply(Jw).sum(axis=1)).ravel()

    Rc = char_vec.transform([s.lower() for s in resumes])
    Jc = char_vec.transform([s.lower() for s in jds])
    cos_c = np.asarray(Rc.multiply(Jc).sum(axis=1)).ravel()

    feats = []
    for idx, r in enumerate(rows):
        res_t = r["resume"]
        jd_t = r["jd"]
        rw = set(re.findall(r"[a-zA-Z0-9+#.]{2,}", res_t.lower()))
        jw = set(re.findall(r"[a-zA-Z0-9+#.]{2,}", jd_t.lower()))
        inter = len(rw & jw)
        jd_cov = inter / max(1, len(jw))
        jaccard = inter / max(1, len(rw | jw))

        res_skills = set(s.lower() for s in extract_skills(res_t)["all_skills"])
        jd_skills = set(s.lower() for s in extract_skills(jd_t)["all_skills"])
        skill_cov = len(res_skills & jd_skills) / len(jd_skills) if jd_skills else jd_cov

        len_ratio = min(5.0, len(res_t) / max(1, len(jd_t)))
        num_density = min(10.0, len(re.findall(r"\d+(?:\.\d+)?%|\d+\+?", res_t)) / max(1.0, len(res_t) / 100.0))
        action_hits = min(15.0, len(re.findall(
            r"\b(?:led|built|designed|developed|optimized|reduced|increased|managed|implemented|architected|delivered|improved|achieved)\b",
            res_t.lower()
        )))
        feats.append([
            float(cos_w[idx]),
            float(cos_c[idx]),
            float(jd_cov),
            float(jaccard),
            float(skill_cov),
            float(len_ratio),
            float(num_density),
            float(action_hits),
            float(len(res_t) / 1000.0),
        ])
    return np.array(feats, dtype=float), word_vec, char_vec


def _eval_binary_branch(name, y_te, probs, cont_scores=None):
    preds = (probs >= 0.5).astype(int)
    res = {
        "acc": round(float(accuracy_score(y_te, preds)) * 100, 2),
        "precision": round(float(precision_score(y_te, preds, zero_division=0)) * 100, 2),
        "recall": round(float(recall_score(y_te, preds, zero_division=0)) * 100, 2),
        "f1": round(float(f1_score(y_te, preds, zero_division=0)) * 100, 2),
        "roc_auc": round(float(roc_auc_score(y_te, probs)) * 100, 2),
        "brier": round(float(brier_score_loss(y_te, probs)), 4),
        "cm": confusion_matrix(y_te, preds).tolist(),
    }
    if cont_scores is not None:
        res["spearman_rho_vs_score"] = round(spearman_corr(probs, cont_scores), 3)
    rho_str = f" | rho={res['spearman_rho_vs_score']}" if cont_scores is not None else ""
    print(
        f"  {name:28s} | Acc={res['acc']:5.2f}% | F1={res['f1']:5.2f}% | "
        f"AUC={res['roc_auc']:5.2f}% | Brier={res['brier']:.4f}{rho_str} | CM={res['cm']}"
    )
    return res


def eval_exp2_netsol_match_and_score(rows):
    print("\n" + "=" * 72)
    print(f"实验 2（全新数据集）：netsol/resume-score-details ({len(rows)}条) 严格 80/20 Train/Test")
    print("=" * 72)
    labels = np.array([r["label"] for r in rows])
    idx_all = np.arange(len(rows))
    tr_idx, te_idx = train_test_split(idx_all, test_size=0.20, stratify=labels, random_state=42)

    tr_rows = [rows[i] for i in tr_idx]
    te_rows = [rows[i] for i in te_idx]
    y_tr = labels[tr_idx]
    y_te = labels[te_idx]
    te_avg_scores = np.array([r["avg_score"] for r in te_rows])

    # A) Zero-shot unsupervised JDMatcher on Test split
    jd_scores_te = []
    jd_cos_te = []
    by_lbl = defaultdict(list)
    for r in te_rows:
        m = JDMatcher.match(r["resume"], r["jd"])
        jd_scores_te.append(m["similarity_score"])
        jd_cos_te.append(m["cosine_similarity"])
        by_lbl[r["label"]].append((m["similarity_score"], m["cosine_similarity"], r["avg_score"]))

    unsupervised_auc = round(float(roc_auc_score(y_te, jd_cos_te)) * 100, 2)
    unsupervised_rho = round(spearman_corr(jd_scores_te, te_avg_scores), 3)
    print(f"  [A] 无监督 JDMatcher 盲测 (Test n={len(te_rows)}):")
    for lbl, name in ((0, "mismatch"), (1, "match")):
        pts = by_lbl[lbl]
        print(
            f"      {name:9s} (n={len(pts):2d}) -> 平均匹配分={np.mean([p[0] for p in pts]):5.1f} | "
            f"平均余弦={np.mean([p[1] for p in pts]):.4f} | 官方均分={np.mean([p[2] for p in pts]):.2f}"
        )
    print(f"      ROC-AUC (match vs mismatch)={unsupervised_auc}% | Spearman rho vs 官方均分={unsupervised_rho}")

    # B) Supervised dual-branch calibrated architecture (fit on Train only + inner OOF weight search)
    tr_pair_txt = [normalize_tech_terms(r["resume"]) + " \n " + normalize_tech_terms(r["jd"]) for r in tr_rows]
    te_pair_txt = [normalize_tech_terms(r["resume"]) + " \n " + normalize_tech_terms(r["jd"]) for r in te_rows]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_t = np.zeros(len(tr_rows), dtype=float)
    oof_i = np.zeros(len(tr_rows), dtype=float)
    for ti, vi in skf.split(tr_rows, y_tr):
        fv = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=5000, sublinear_tf=True)
        X_ft = fv.fit_transform([tr_pair_txt[k] for k in ti])
        X_fv = fv.transform([tr_pair_txt[k] for k in vi])
        ft_clf = CalibratedClassifierCV(LogisticRegression(C=1.0, max_iter=500, class_weight="balanced"), method="sigmoid", cv=3)
        ft_clf.fit(X_ft, y_tr[ti])
        oof_t[vi] = ft_clf.predict_proba(X_fv)[:, 1]

        X_fi_t, fwv, fcv = _extract_netsol_interaction_feats([tr_rows[k] for k in ti])
        X_fi_v, _, _ = _extract_netsol_interaction_feats([tr_rows[k] for k in vi], word_vec=fwv, char_vec=fcv)
        fi_clf = CalibratedClassifierCV(
            RandomForestClassifier(n_estimators=150, max_depth=6, min_samples_leaf=3, random_state=42, class_weight="balanced"),
            method="sigmoid",
            cv=3,
        )
        fi_clf.fit(X_fi_t, y_tr[ti])
        oof_i[vi] = fi_clf.predict_proba(X_fi_v)[:, 1]

    oof_weights = optimize_ensemble_weights(oof_t, oof_i, y_tr)

    txt_vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=5000, sublinear_tf=True)
    X_tr_txt = txt_vec.fit_transform(tr_pair_txt)
    X_te_txt = txt_vec.transform(te_pair_txt)

    clf_txt = CalibratedClassifierCV(
        LogisticRegression(C=1.0, max_iter=500, class_weight="balanced"), method="sigmoid", cv=5
    )
    clf_txt.fit(X_tr_txt, y_tr)
    p_txt = clf_txt.predict_proba(X_te_txt)[:, 1]

    X_tr_int, w_vec, c_vec = _extract_netsol_interaction_feats(tr_rows)
    X_te_int, _, _ = _extract_netsol_interaction_feats(te_rows, word_vec=w_vec, char_vec=c_vec)
    clf_int = CalibratedClassifierCV(
        RandomForestClassifier(n_estimators=150, max_depth=6, min_samples_leaf=3, random_state=42, class_weight="balanced"),
        method="sigmoid",
        cv=5,
    )
    clf_int.fit(X_tr_int, y_tr)
    p_int = clf_int.predict_proba(X_te_int)[:, 1]

    p_fixed = 0.5 * p_txt + 0.5 * p_int
    p_oof = oof_weights["text"] * p_txt + oof_weights["struct"] * p_int
    print(f"  [B] 有监督双模校准模型 (Train={len(tr_rows)} -> Test={len(te_rows)}, OOF权重={oof_weights}):")
    return {
        "train_n": len(tr_rows),
        "test_n": len(te_rows),
        "test_label_dist": dict(Counter(int(x) for x in y_te)),
        "oof_weights": oof_weights,
        "unsupervised_jd_matcher": {
            "roc_auc": unsupervised_auc,
            "spearman_rho_vs_score": unsupervised_rho,
            "mismatch_avg_score": round(float(np.mean([p[0] for p in by_lbl[0]])), 2),
            "match_avg_score": round(float(np.mean([p[0] for p in by_lbl[1]])), 2),
        },
        "text_branch_logreg": _eval_binary_branch("Text Branch (TF-IDF+LogReg)", y_te, p_txt, te_avg_scores),
        "interaction_branch_rf": _eval_binary_branch("Interaction Branch (9D+RF)", y_te, p_int, te_avg_scores),
        "dual_calibrated_ensemble": _eval_binary_branch("Fixed 50/50 Ensemble", y_te, p_fixed, te_avg_scores),
        "oof_adaptive_ensemble": _eval_binary_branch(f"OOF Adaptive ({oof_weights['text']}/{oof_weights['struct']})", y_te, p_oof, te_avg_scores),
    }


def _build_screening_struct_feats(rows):
    edu_map = {"high school": 1.0, "b.sc": 2.0, "b.tech": 2.0, "bachelor": 2.0, "m.sc": 3.0, "m.tech": 3.0, "mba": 3.0, "master": 3.0, "ph.d": 4.0, "phd": 4.0}
    feats = []
    for r in rows:
        edu_l = r["education"].lower()
        edu_rank = 2.0
        for k, v in edu_map.items():
            if k in edu_l:
                edu_rank = v
                break
        skill_cnt = len([s for s in r["skills"].split(",") if s.strip()])
        has_cert = 0.0 if r["certifications"].lower() in ("", "none", "n/a") else 1.0
        feats.append([
            r["experience_years"] / 15.0,
            r["projects_count"] / 10.0,
            r["salary_expectation"] / 120000.0,
            skill_cnt / 8.0,
            edu_rank / 4.0,
            has_cert,
        ])
    return np.array(feats, dtype=float)


def _screening_text(r):
    return f"Role: {r['job_role']}. Skills: {r['skills']}. Education: {r['education']}. Certifications: {r['certifications']}."


def eval_exp3_ai_screening(rows):
    print("\n" + "=" * 72)
    print(f"实验 3（全新数据集）：SantoshDN/ai-resume-screening ({len(rows)}条) 严格 80/20 Train/Test")
    print("=" * 72)
    print("  [防泄露约束] 训练输入严格排除 AI Score (0-100)，仅使用客观履历字段")
    labels = np.array([r["label"] for r in rows])
    idx_all = np.arange(len(rows))
    tr_idx, te_idx = train_test_split(idx_all, test_size=0.20, stratify=labels, random_state=42)

    tr_rows = [rows[i] for i in tr_idx]
    te_rows = [rows[i] for i in te_idx]
    y_tr = labels[tr_idx]
    y_te = labels[te_idx]
    te_ai_scores = np.array([r["ai_score"] for r in te_rows])

    tr_texts = [_screening_text(r) for r in tr_rows]
    te_texts = [_screening_text(r) for r in te_rows]
    X_tr_st = _build_screening_struct_feats(tr_rows)
    X_te_st = _build_screening_struct_feats(te_rows)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_t = np.zeros(len(tr_rows), dtype=float)
    oof_s = np.zeros(len(tr_rows), dtype=float)
    for ti, vi in skf.split(tr_rows, y_tr):
        fv = TfidfVectorizer(ngram_range=(1, 2), max_features=3000, sublinear_tf=True)
        X_ft = fv.fit_transform([tr_texts[k] for k in ti])
        X_fv = fv.transform([tr_texts[k] for k in vi])
        ft_clf = CalibratedClassifierCV(LogisticRegression(C=1.0, max_iter=500, class_weight="balanced"), method="sigmoid", cv=3)
        ft_clf.fit(X_ft, y_tr[ti])
        oof_t[vi] = ft_clf.predict_proba(X_fv)[:, 1]

        fs_clf = CalibratedClassifierCV(
            RandomForestClassifier(n_estimators=150, max_depth=6, min_samples_leaf=3, random_state=42, class_weight="balanced"),
            method="sigmoid",
            cv=3,
        )
        fs_clf.fit(X_tr_st[ti], y_tr[ti])
        oof_s[vi] = fs_clf.predict_proba(X_tr_st[vi])[:, 1]

    oof_weights = optimize_ensemble_weights(oof_t, oof_s, y_tr)

    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=3000, sublinear_tf=True)
    X_tr_txt = vec.fit_transform(tr_texts)
    X_te_txt = vec.transform(te_texts)

    clf_txt = CalibratedClassifierCV(
        LogisticRegression(C=1.0, max_iter=500, class_weight="balanced"), method="sigmoid", cv=5
    )
    clf_txt.fit(X_tr_txt, y_tr)
    p_txt = clf_txt.predict_proba(X_te_txt)[:, 1]

    clf_st = CalibratedClassifierCV(
        RandomForestClassifier(n_estimators=150, max_depth=6, min_samples_leaf=3, random_state=42, class_weight="balanced"),
        method="sigmoid",
        cv=5,
    )
    clf_st.fit(X_tr_st, y_tr)
    p_st = clf_st.predict_proba(X_te_st)[:, 1]

    p_fixed = 0.5 * p_txt + 0.5 * p_st
    p_oof = oof_weights["text"] * p_txt + oof_weights["struct"] * p_st
    print(f"  Train={len(tr_rows)} (Hire={int(y_tr.sum())}) | Test={len(te_rows)} (Hire={int(y_te.sum())}) | OOF权重={oof_weights}")
    return {
        "train_n": len(tr_rows),
        "test_n": len(te_rows),
        "test_hire_count": int(y_te.sum()),
        "oof_weights": oof_weights,
        "text_branch_logreg": _eval_binary_branch("Text Branch (TF-IDF+LogReg)", y_te, p_txt, te_ai_scores),
        "struct_branch_rf": _eval_binary_branch("Struct Branch (6D+RF)", y_te, p_st, te_ai_scores),
        "dual_calibrated_ensemble": _eval_binary_branch("Fixed 50/50 Ensemble", y_te, p_fixed, te_ai_scores),
        "oof_adaptive_ensemble": _eval_binary_branch(f"OOF Adaptive ({oof_weights['text']}/{oof_weights['struct']})", y_te, p_oof, te_ai_scores),
    }


def main():
    with open(os.path.join(BENCH_DIR, "unseen_resume_cls_official.json"), "r", encoding="utf-8") as f:
        cls_bundle = json.load(f)
    with open(os.path.join(BENCH_DIR, "unseen_netsol_score.json"), "r", encoding="utf-8") as f:
        netsol_rows = json.load(f)
    with open(os.path.join(BENCH_DIR, "unseen_ai_screening.json"), "r", encoding="utf-8") as f:
        screening_rows = json.load(f)

    report = {
        "exp1_resume_classification_official": eval_exp1_resume_classification(cls_bundle),
        "exp2_netsol_resume_score_details": eval_exp2_netsol_match_and_score(netsol_rows),
        "exp3_ai_resume_screening": eval_exp3_ai_screening(screening_rows),
    }

    out_path = os.path.join(BENCH_DIR, "unseen_benchmark_report.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n全新公开基准完整评测报告已保存至: {out_path}")


if __name__ == "__main__":
    main()
