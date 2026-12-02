"""
Strict Train / Test Evaluation on 3 Public Resume Benchmarks:
Exp A: Zero-shot evaluation of current Resume Scorer on FairCV 59 unique Chinese resumes
Exp B: 70/30 Hold-out & Cross-Domain transfer test on Chinese corpus (Local 60 + FairCV 45)
Exp C: 80/20 Train/Test on 1,000-row AzharAli05/Resume-Screening-Dataset (3 classical ML baselines)
Exp D: Official Train (900) -> Official Test (600) on cnamuangtoun/resume-job-description-fit (JDMatcher vs Supervised Matcher)

All vectorizers and scalers are strictly fit on training splits only (zero data leakage).
Does NOT overwrite any production code or model weights.
"""
import json
import os
import re
import sys
from collections import defaultdict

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

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from app.scorer.ml_model import (
    JDMatcher,
    compute_composite_score,
    extract_structural_features,
    get_quality_evaluator,
    get_role_classifier,
    jieba_tokenize,
    normalize_tech_terms,
    optimize_ensemble_weights,
)
from app.scorer.project_evaluator import evaluate_all_projects
from app.scorer.rules import run_rule_evaluation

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


# Map FairCV's 14 Chinese positions to our 8 career tracks
FAIRCV_TO_TRACK = {
    "后端开发工程师": "后端开发",
    "全栈开发工程师": "后端开发",
    "系统架构师": "后端开发",
    "前端开发工程师": "前端开发",
    "机器学习工程师": "数据与算法",
    "计算机视觉工程师": "数据与算法",
    "自然语言处理工程师": "数据与算法",
    "推荐算法工程师": "数据与算法",
    "Android开发工程师": "客户端开发",
    "iOS开发工程师": "客户端开发",
    "安全架构师": "网络安全",
    "DevOps架构师": "测试与运维",
    "技术产品经理": "产品与运营",
    "业务产品经理": "产品与运营",
}


def _fit_chinese_dual_with_oof(X_tr_txt, y_tr):
    """Fit calibrated text/struct branches and learn OOF weights strictly inside training set."""
    X_tr_st = np.array([extract_structural_features(t) for t in X_tr_txt])
    min_cls = int(min((y_tr == 1).sum(), (y_tr == 0).sum()))
    n_splits = max(2, min(5, min_cls))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    oof_t = np.zeros(len(X_tr_txt), dtype=float)
    oof_s = np.zeros(len(X_tr_txt), dtype=float)
    for tr_i, va_i in skf.split(X_tr_txt, y_tr):
        fv = TfidfVectorizer(tokenizer=jieba_tokenize, token_pattern=None, min_df=1, max_features=1500, sublinear_tf=True)
        X_ft = fv.fit_transform([X_tr_txt[i] for i in tr_i])
        X_fv = fv.transform([X_tr_txt[i] for i in va_i])
        inner_cv = max(2, min(3, int(min((y_tr[tr_i] == 1).sum(), (y_tr[tr_i] == 0).sum()))))
        ct = CalibratedClassifierCV(LogisticRegression(C=1.0, max_iter=500, class_weight="balanced"), method="sigmoid", cv=inner_cv)
        ct.fit(X_ft, y_tr[tr_i])
        cs = CalibratedClassifierCV(
            RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5, min_samples_leaf=2, class_weight="balanced"),
            method="sigmoid",
            cv=inner_cv,
        )
        cs.fit(X_tr_st[tr_i], y_tr[tr_i])
        oof_t[va_i] = ct.predict_proba(X_fv)[:, 1]
        oof_s[va_i] = cs.predict_proba(X_tr_st[va_i])[:, 1]

    weights = optimize_ensemble_weights(oof_t, oof_s, y_tr)

    vec = TfidfVectorizer(tokenizer=jieba_tokenize, token_pattern=None, min_df=1, max_features=1500, sublinear_tf=True)
    X_tr_tf = vec.fit_transform(X_tr_txt)
    clf_txt = CalibratedClassifierCV(LogisticRegression(C=1.0, max_iter=500, class_weight="balanced"), method="sigmoid", cv=n_splits)
    clf_txt.fit(X_tr_tf, y_tr)
    clf_st = CalibratedClassifierCV(
        RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5, min_samples_leaf=2, class_weight="balanced"),
        method="sigmoid",
        cv=n_splits,
    )
    clf_st.fit(X_tr_st, y_tr)
    return vec, X_tr_tf, clf_txt, clf_st, weights


def _build_local_only_zero_shot_scorer():
    """Fit a temporary QualityEvaluator-compatible scorer strictly on non-FairCV local samples (zero leakage)."""
    local_path = os.path.join(PROJECT_ROOT, "data", "resumes_corpus.json")
    with open(local_path, "r", encoding="utf-8") as f:
        corpus = json.load(f)

    local_pos = [s for s in corpus["positive"] if not str(s.get("category", "")).startswith("faircv_")]
    local_neg = [s for s in corpus["negative"] if not str(s.get("category", "")).startswith("faircv_")]
    samples = local_pos + local_neg
    texts = [s["text"] for s in samples]
    labels = np.array([1] * len(local_pos) + [0] * len(local_neg))

    vec, X_tf, clf_txt, clf_st, weights = _fit_chinese_dual_with_oof(texts, labels)

    pos_vecs = X_tf[:len(local_pos)].toarray()
    pos_centroid = np.mean(pos_vecs, axis=0, keepdims=True)
    pos_centroid = pos_centroid / (np.linalg.norm(pos_centroid) + 1e-9)

    campus_idx = [i for i, s in enumerate(local_pos) if s.get("is_student", False)]
    social_idx = [i for i, s in enumerate(local_pos) if not s.get("is_student", False)]
    campus_centroid = np.mean(pos_vecs[campus_idx], axis=0, keepdims=True) if campus_idx else pos_centroid
    campus_centroid = campus_centroid / (np.linalg.norm(campus_centroid) + 1e-9)
    social_centroid = np.mean(pos_vecs[social_idx], axis=0, keepdims=True) if social_idx else pos_centroid
    social_centroid = social_centroid / (np.linalg.norm(social_centroid) + 1e-9)

    def _eval(txt: str):
        is_campus = any(k in txt for k in ["至今", "在读", "本科", "硕士", "学院", "大学", "专业", "GPA", "gpa", "蓝桥杯", "竞赛", "奖学金", "研究生"])
        centroid = campus_centroid if is_campus else social_centroid
        x_t = vec.transform([txt])
        p_t = float(clf_txt.predict_proba(x_t)[0][1])
        p_s = float(clf_st.predict_proba([extract_structural_features(txt)])[0][1])
        pass_rate = int(round((weights["text"] * p_t + weights["struct"] * p_s) * 100))
        x_norm = x_t.toarray() / (np.linalg.norm(x_t.toarray()) + 1e-9)
        raw_sim = float(np.dot(x_norm, centroid.T)[0][0])
        bench_sim = int(min(100, max(5, round(raw_sim * 135))))
        return {"pass_rate": pass_rate, "benchmark_similarity": bench_sim}

    return _eval, len(local_pos), len(local_neg), weights


def run_exp_a(faircv_data):
    print("\n" + "=" * 65)
    print("实验 A：纯中文 FairCV (59份独立去重简历) 严格零样本外部盲测")
    print("=" * 65)
    role_clf = get_role_classifier()
    strict_eval, l_pos, l_neg, strict_weights = _build_local_only_zero_shot_scorer()
    prod_eval = get_quality_evaluator()
    print(f"  [严格零样本评分器] 仅使用非 FairCV 本地语料训练 (n={l_pos + l_neg}: 正 {l_pos} / 负 {l_neg}, OOF权重={strict_weights})")
    tier_map = {"极低": 1, "低": 2, "中": 3, "高": 4, "极高": 5}

    by_tier = defaultdict(list)
    tier_nums, overall_scores, ml_rates, proj_scores, quant_scores = [], [], [], [], []
    prod_overall_scores = []
    top1_hits, top2_hits = 0, 0

    for item in faircv_data:
        txt = item["content"]
        rule_res = run_rule_evaluation(txt)
        role_preds = role_clf.predict(txt)
        qual_res = strict_eval(txt)
        prod_qual = prod_eval.evaluate(txt, mode="auto")
        jd_res = JDMatcher.match(txt, "")
        proj_res = evaluate_all_projects(txt, target_role=role_preds[0]["role"], verify_github=False)
        comp = compute_composite_score(rule_res, role_preds, jd_res, qual_res, proj_res)
        prod_comp = compute_composite_score(rule_res, role_preds, jd_res, prod_qual, proj_res)

        lvl = item["skill_level"]
        t_num = tier_map[lvl]
        tier_nums.append(t_num)
        overall_scores.append(comp["overall_score"])
        prod_overall_scores.append(prod_comp["overall_score"])
        ml_rates.append(qual_res["pass_rate"])
        proj_scores.append(proj_res["overall_score"])
        quant_scores.append(rule_res["quantification"]["score"])

        by_tier[lvl].append({
            "overall": comp["overall_score"],
            "prod_overall": prod_comp["overall_score"],
            "ml_pass": qual_res["pass_rate"],
            "proj": proj_res["overall_score"],
            "quant": rule_res["quantification"]["score"],
        })

        true_track = FAIRCV_TO_TRACK.get(item["position"])
        pred_tracks = [r["role"] for r in role_preds]
        if pred_tracks[0] == true_track:
            top1_hits += 1
        if true_track in pred_tracks[:2]:
            top2_hits += 1

    tier_summary = {}
    for lvl in ["极低", "低", "中", "高", "极高"]:
        rows = by_tier[lvl]
        tier_summary[lvl] = {
            "count": len(rows),
            "avg_overall": round(float(np.mean([r["overall"] for r in rows])), 1),
            "avg_prod_overall": round(float(np.mean([r["prod_overall"] for r in rows])), 1),
            "avg_ml_pass": round(float(np.mean([r["ml_pass"] for r in rows])), 1),
            "avg_proj": round(float(np.mean([r["proj"] for r in rows])), 1),
            "avg_quant": round(float(np.mean([r["quant"] for r in rows])), 1),
        }
        s = tier_summary[lvl]
        print(f"  [{lvl:2s}] (n={s['count']:2d}) | 零样本综合: {s['avg_overall']:5.1f} (线上模型: {s['avg_prod_overall']:5.1f}) | ML通过率: {s['avg_ml_pass']:5.1f}% | 项目: {s['avg_proj']:5.1f} | 量化: {s['avg_quant']:5.1f}")

    rho_overall = round(spearman_corr(tier_nums, overall_scores), 3)
    rho_prod = round(spearman_corr(tier_nums, prod_overall_scores), 3)
    rho_ml = round(spearman_corr(tier_nums, ml_rates), 3)
    rho_quant = round(spearman_corr(tier_nums, quant_scores), 3)
    top1_acc = round(top1_hits / len(faircv_data) * 100, 1)
    top2_acc = round(top2_hits / len(faircv_data) * 100, 1)

    print(f"  Spearman 等级相关性 rho -> 严格零样本综合分: {rho_overall} (线上模型: {rho_prod}), ML通过率: {rho_ml}, 量化分: {rho_quant}")
    print(f"  14 岗位 -> 8 赛道零样本分类准确率 -> Top-1: {top1_acc}% ({top1_hits}/59) | Top-2: {top2_acc}% ({top2_hits}/59)")

    return {
        "local_train_n": l_pos + l_neg,
        "tier_summary": tier_summary,
        "spearman_rho": {"overall_zero_shot": rho_overall, "overall_prod": rho_prod, "ml_pass": rho_ml, "quant": rho_quant},
        "role_zero_shot_acc": {"top1_pct": top1_acc, "top2_pct": top2_acc, "n": len(faircv_data)},
    }


def _train_eval_chinese_quality(X_tr_txt, y_tr, X_te_txt, y_te):
    vec, _, clf_txt, clf_st, weights = _fit_chinese_dual_with_oof(X_tr_txt, y_tr)
    X_te_tf = vec.transform(X_te_txt)
    X_te_st = np.array([extract_structural_features(t) for t in X_te_txt])

    p_tr_te_txt = clf_txt.predict_proba(X_te_tf)[:, 1]
    p_tr_te_st = clf_st.predict_proba(X_te_st)[:, 1]
    p_fixed = 0.5 * p_tr_te_txt + 0.5 * p_tr_te_st
    p_oof = weights["text"] * p_tr_te_txt + weights["struct"] * p_tr_te_st

    preds_fixed = (p_fixed >= 0.5).astype(int)
    preds_oof = (p_oof >= 0.5).astype(int)

    return {
        "train_n": len(X_tr_txt),
        "test_n": len(X_te_txt),
        "oof_weights": weights,
        "acc": round(float(accuracy_score(y_te, preds_oof)) * 100, 2),
        "precision": round(float(precision_score(y_te, preds_oof, zero_division=0)) * 100, 2),
        "recall": round(float(recall_score(y_te, preds_oof, zero_division=0)) * 100, 2),
        "f1": round(float(f1_score(y_te, preds_oof, zero_division=0)) * 100, 2),
        "roc_auc": round(float(roc_auc_score(y_te, p_oof)) * 100, 2),
        "brier": round(float(brier_score_loss(y_te, p_oof)), 4),
        "confusion_matrix": confusion_matrix(y_te, preds_oof).tolist(),
        "fixed_50_50": {
            "acc": round(float(accuracy_score(y_te, preds_fixed)) * 100, 2),
            "f1": round(float(f1_score(y_te, preds_fixed, zero_division=0)) * 100, 2),
            "roc_auc": round(float(roc_auc_score(y_te, p_fixed)) * 100, 2),
            "brier": round(float(brier_score_loss(y_te, p_fixed)), 4),
            "confusion_matrix": confusion_matrix(y_te, preds_fixed).tolist(),
        },
        "text_only_acc": round(float(accuracy_score(y_te, (p_tr_te_txt >= 0.5).astype(int))) * 100, 2),
        "struct_only_acc": round(float(accuracy_score(y_te, (p_tr_te_st >= 0.5).astype(int))) * 100, 2),
    }


def run_exp_b(faircv_data):
    print("\n" + "=" * 65)
    print("实验 B：中文去偏语料 (互斥本地语料 vs FairCV高低梯队45份) 留出测试与跨源迁移")
    print("=" * 65)
    local_path = os.path.join(PROJECT_ROOT, "data", "resumes_corpus.json")
    with open(local_path, "r", encoding="utf-8") as f:
        local_corpus = json.load(f)

    # Strictly filter out faircv_* samples so local_texts and fair_texts are 100% disjoint
    local_pos = [s["text"] for s in local_corpus["positive"] if not str(s.get("category", "")).startswith("faircv_")]
    local_neg = [s["text"] for s in local_corpus["negative"] if not str(s.get("category", "")).startswith("faircv_")]
    local_texts = local_pos + local_neg
    local_labels = [1] * len(local_pos) + [0] * len(local_neg)

    fair_texts, fair_labels = [], []
    for item in faircv_data:
        if item["skill_level"] in ("高", "极高"):
            fair_texts.append(item["content"])
            fair_labels.append(1)
        elif item["skill_level"] in ("低", "极低"):
            fair_texts.append(item["content"])
            fair_labels.append(0)

    all_texts = local_texts + fair_texts
    all_labels = np.array(local_labels + fair_labels)

    X_tr, X_te, y_tr, y_te = train_test_split(all_texts, all_labels, test_size=0.30, stratify=all_labels, random_state=42)
    b1 = _train_eval_chinese_quality(X_tr, y_tr, X_te, y_te)
    print(f"  [B1] 70/30 严格留出测试 (Train={b1['train_n']}, Test={b1['test_n']}):")
    print(f"       OOF自适应({b1['oof_weights']}): Acc={b1['acc']}% | F1={b1['f1']}% | ROC-AUC={b1['roc_auc']}% | Brier={b1['brier']} (固定50/50 Acc={b1['fixed_50_50']['acc']}%, 文本={b1['text_only_acc']}%, 结构={b1['struct_only_acc']}%)")

    b2_local_to_fair = _train_eval_chinese_quality(local_texts, np.array(local_labels), fair_texts, np.array(fair_labels))
    print(f"  [B2-1] 跨源盲测 (Train=纯本地{len(local_texts)} -> Test=FairCV {len(fair_texts)}):")
    print(f"       OOF自适应({b2_local_to_fair['oof_weights']}): Acc={b2_local_to_fair['acc']}% | F1={b2_local_to_fair['f1']}% | ROC-AUC={b2_local_to_fair['roc_auc']}% | Brier={b2_local_to_fair['brier']} (固定50/50 Acc={b2_local_to_fair['fixed_50_50']['acc']}%, 文本={b2_local_to_fair['text_only_acc']}%, 结构={b2_local_to_fair['struct_only_acc']}%)")

    b2_fair_to_local = _train_eval_chinese_quality(fair_texts, np.array(fair_labels), local_texts, np.array(local_labels))
    print(f"  [B2-2] 跨源盲测 (Train=FairCV {len(fair_texts)} -> Test=纯本地{len(local_texts)}):")
    print(f"       OOF自适应({b2_fair_to_local['oof_weights']}): Acc={b2_fair_to_local['acc']}% | F1={b2_fair_to_local['f1']}% | ROC-AUC={b2_fair_to_local['roc_auc']}% | Brier={b2_fair_to_local['brier']} (固定50/50 Acc={b2_fair_to_local['fixed_50_50']['acc']}%, 文本={b2_fair_to_local['text_only_acc']}%, 结构={b2_fair_to_local['struct_only_acc']}%)")

    return {"holdout_70_30": b1, "local_to_faircv": b2_local_to_fair, "faircv_to_local": b2_fair_to_local}


def _pair_interaction_features(rows, vec_fit=None):
    resumes = [r["resume"] for r in rows]
    jds = [r["jd"] for r in rows]
    if vec_fit is None:
        vec_fit = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=6000, sublinear_tf=True)
        vec_fit.fit(resumes + jds)
    R = vec_fit.transform(resumes)
    J = vec_fit.transform(jds)
    # Row-wise cosine similarity (L2 normalized rows)
    cos_sims = np.asarray(R.multiply(J).sum(axis=1)).ravel()

    feats = []
    for idx, r in enumerate(rows):
        res_t = r["resume"]
        jd_t = r["jd"]
        res_words = set(re.findall(r"[a-zA-Z0-9+#.]{2,}", res_t.lower()))
        jd_words = set(re.findall(r"[a-zA-Z0-9+#.]{2,}", jd_t.lower()))
        overlap_ratio = len(res_words & jd_words) / max(1, len(jd_words))
        len_ratio = len(res_t) / max(1, len(jd_t))
        num_density = len(re.findall(r"\d+(?:\.\d+)?%|\d+\+?", res_t)) / max(1.0, len(res_t) / 100.0)
        action_hits = len(re.findall(r"\b(?:led|built|designed|developed|optimized|reduced|increased|managed|implemented|architected|delivered)\b", res_t.lower()))
        feats.append([cos_sims[idx], overlap_ratio, min(5.0, len_ratio), min(10.0, num_density), min(15.0, action_hits), len(res_t) / 1000.0])
    return np.array(feats, dtype=float), vec_fit


def run_exp_c(screening_data):
    print("\n" + "=" * 65)
    print(f"实验 C：大规模公开初筛数据 Resume-Screening ({len(screening_data)}条) 严格 80/20 Train/Test")
    print("=" * 65)
    labels = np.array([r["label"] for r in screening_data])
    idx_all = np.arange(len(screening_data))
    tr_idx, te_idx = train_test_split(idx_all, test_size=0.20, stratify=labels, random_state=42)

    tr_rows = [screening_data[i] for i in tr_idx]
    te_rows = [screening_data[i] for i in te_idx]
    y_tr = labels[tr_idx]
    y_te = labels[te_idx]

    # Baseline 1: Resume TF-IDF + LogisticRegression
    tf_vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=5000, sublinear_tf=True)
    X_tr_b1 = tf_vec.fit_transform([r["resume"] for r in tr_rows])
    X_te_b1 = tf_vec.transform([r["resume"] for r in te_rows])
    clf_b1 = LogisticRegression(C=1.5, max_iter=500)
    clf_b1.fit(X_tr_b1, y_tr)
    p_b1 = clf_b1.predict_proba(X_te_b1)[:, 1]

    # Baseline 2: Resume-JD Interaction Features + RandomForest
    X_tr_b2, pair_vec = _pair_interaction_features(tr_rows)
    X_te_b2, _ = _pair_interaction_features(te_rows, vec_fit=pair_vec)
    clf_b2 = RandomForestClassifier(n_estimators=150, max_depth=8, min_samples_leaf=3, random_state=42)
    clf_b2.fit(X_tr_b2, y_tr)
    p_b2 = clf_b2.predict_proba(X_te_b2)[:, 1]

    # Ensemble
    p_ens = 0.6 * p_b1 + 0.4 * p_b2

    def _metrics(probs, name):
        preds = (probs >= 0.5).astype(int)
        res = {
            "acc": round(float(accuracy_score(y_te, preds)) * 100, 2),
            "f1": round(float(f1_score(y_te, preds)) * 100, 2),
            "roc_auc": round(float(roc_auc_score(y_te, probs)) * 100, 2),
            "cm": confusion_matrix(y_te, preds).tolist(),
        }
        print(f"  {name:34s} | Acc={res['acc']:5.2f}% | F1={res['f1']:5.2f}% | AUC={res['roc_auc']:5.2f}% | CM={res['cm']}")
        return res

    print(f"  Train={len(tr_rows)} (select={int(y_tr.sum())}) | Test={len(te_rows)} (select={int(y_te.sum())})")
    return {
        "train_n": len(tr_rows),
        "test_n": len(te_rows),
        "b1_tfidf_logreg": _metrics(p_b1, "Baseline 1 (TF-IDF + LogReg)"),
        "b2_interaction_rf": _metrics(p_b2, "Baseline 2 (JD交互特征 + RF)"),
        "ensemble": _metrics(p_ens, "Ensemble (文本 + 交互特征集成)"),
    }


def _build_jdfit_features(rows, vec_res=None, vec_jd=None, vec_pair=None):
    resumes = [normalize_tech_terms(r["resume"]) for r in rows]
    jds = [normalize_tech_terms(r["jd"]) for r in rows]

    if vec_pair is None:
        vec_pair = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=6000, sublinear_tf=True)
        vec_pair.fit(resumes + jds)
    R_p = vec_pair.transform(resumes)
    J_p = vec_pair.transform(jds)
    cos_word = np.asarray(R_p.multiply(J_p).sum(axis=1)).ravel()

    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=8000, sublinear_tf=True)
    # Use shared char vocabulary from current split if fitting, else pass-through
    if vec_res is None:
        vec_res = TfidfVectorizer(stop_words="english", max_features=1200, sublinear_tf=True)
        X_r = vec_res.fit_transform(resumes).toarray()
        vec_jd = TfidfVectorizer(stop_words="english", max_features=1200, sublinear_tf=True)
        X_j = vec_jd.fit_transform(jds).toarray()
    else:
        X_r = vec_res.transform(resumes).toarray()
        X_j = vec_jd.transform(jds).toarray()

    pair_scalars = []
    for idx, r in enumerate(rows):
        rw = set(re.findall(r"[a-zA-Z0-9+#.]{2,}", r["resume"].lower()))
        jw = set(re.findall(r"[a-zA-Z0-9+#.]{2,}", r["jd"].lower()))
        inter = len(rw & jw)
        jd_cov = inter / max(1, len(jw))
        res_cov = inter / max(1, len(rw))
        jaccard = inter / max(1, len(rw | jw))
        len_ratio = len(r["resume"]) / max(1, len(r["jd"]))
        pair_scalars.append([cos_word[idx], jd_cov, res_cov, jaccard, min(5.0, len_ratio), len(r["resume"]) / 1000.0, len(r["jd"]) / 1000.0])

    scalars = np.array(pair_scalars, dtype=float)
    X_full = np.hstack([scalars, X_r, X_j])
    return X_full, scalars, vec_res, vec_jd, vec_pair


def run_exp_d(jdfit_bundle):
    print("\n" + "=" * 65)
    print("实验 D：官方预划分 JD-Fit (官方Train=900 -> 官方Test=600) 人岗匹配评测")
    print("=" * 65)
    tr_rows = jdfit_bundle["train"]
    te_rows = jdfit_bundle["test"]

    # D1: Unsupervised existing JDMatcher on Official Test Split
    cos_by_lbl = defaultdict(list)
    score_by_lbl = defaultdict(list)
    good_vs_no_y, good_vs_no_s = [], []

    for r in te_rows:
        m = JDMatcher.match(r["resume"], r["jd"])
        cos_by_lbl[r["label"]].append(m["cosine_similarity"])
        score_by_lbl[r["label"]].append(m["similarity_score"])
        if r["label"] == "Good Fit":
            good_vs_no_y.append(1)
            good_vs_no_s.append(m["cosine_similarity"])
        elif r["label"] == "No Fit":
            good_vs_no_y.append(0)
            good_vs_no_s.append(m["cosine_similarity"])

    d1_summary = {}
    print("  [D1] 现有无监督 JDMatcher 在官方 Test (600条) 上盲测:")
    for lbl in ["No Fit", "Potential Fit", "Good Fit"]:
        avg_c = round(float(np.mean(cos_by_lbl[lbl])), 4)
        avg_s = round(float(np.mean(score_by_lbl[lbl])), 1)
        d1_summary[lbl] = {"n": len(cos_by_lbl[lbl]), "avg_cosine": avg_c, "avg_score": avg_s}
        print(f"       {lbl:14s} (n={len(cos_by_lbl[lbl]):3d}) -> 平均余弦={avg_c:.4f} | 平均匹配分={avg_s}")

    d1_auc = round(float(roc_auc_score(good_vs_no_y, good_vs_no_s)) * 100, 2)
    print(f"       区分 Good Fit vs No Fit 的 ROC-AUC: {d1_auc}%")

    # D2: Supervised Matchers fit ONLY on Official Train (900) -> Evaluated on Official Test (600)
    lbl_to_3 = {"No Fit": 0, "Potential Fit": 1, "Good Fit": 2}
    y3_tr = np.array([lbl_to_3[r["label"]] for r in tr_rows])
    y3_te = np.array([lbl_to_3[r["label"]] for r in te_rows])
    y2_tr = (y3_tr > 0).astype(int)  # Any Fit (Potential or Good) vs No Fit
    y2_te = (y3_te > 0).astype(int)

    X_tr_full, X_tr_sc, v_r, v_j, v_p = _build_jdfit_features(tr_rows)
    X_te_full, X_te_sc, _, _, _ = _build_jdfit_features(te_rows, vec_res=v_r, vec_jd=v_j, vec_pair=v_p)

    # Classifier 1: LogisticRegression on full interaction + TFIDF
    lr3 = LogisticRegression(C=1.0, max_iter=500)
    lr3.fit(X_tr_full, y3_tr)
    p3_lr = lr3.predict(X_te_full)

    lr2 = LogisticRegression(C=1.0, max_iter=500)
    lr2.fit(X_tr_full, y2_tr)
    prob2_lr = lr2.predict_proba(X_te_full)[:, 1]
    p2_lr = (prob2_lr >= 0.5).astype(int)

    # Classifier 2: HistGradientBoosting on interaction scalars + top SVD? Use RF on full
    rf3 = RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42)
    rf3.fit(X_tr_full, y3_tr)
    p3_rf = rf3.predict(X_te_full)

    rf2 = RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42)
    rf2.fit(X_tr_full, y2_tr)
    prob2_rf = rf2.predict_proba(X_te_full)[:, 1]
    p2_rf = (prob2_rf >= 0.5).astype(int)

    print("  [D2] 有监督模型 (Official Train 900 -> Official Test 600):")
    d2_res = {
        "logreg_3class_acc": round(float(accuracy_score(y3_te, p3_lr)) * 100, 2),
        "logreg_3class_macro_f1": round(float(f1_score(y3_te, p3_lr, average="macro")) * 100, 2),
        "rf_3class_acc": round(float(accuracy_score(y3_te, p3_rf)) * 100, 2),
        "rf_3class_macro_f1": round(float(f1_score(y3_te, p3_rf, average="macro")) * 100, 2),
        "logreg_2class_acc": round(float(accuracy_score(y2_te, p2_lr)) * 100, 2),
        "logreg_2class_auc": round(float(roc_auc_score(y2_te, prob2_lr)) * 100, 2),
        "rf_2class_acc": round(float(accuracy_score(y2_te, p2_rf)) * 100, 2),
        "rf_2class_auc": round(float(roc_auc_score(y2_te, prob2_rf)) * 100, 2),
    }
    print(f"       3分类 (No/Potential/Good) -> LogReg Acc={d2_res['logreg_3class_acc']}% (Macro-F1={d2_res['logreg_3class_macro_f1']}%) | RF Acc={d2_res['rf_3class_acc']}% (Macro-F1={d2_res['rf_3class_macro_f1']}%)")
    print(f"       2分类 (Fit vs No Fit)     -> LogReg Acc={d2_res['logreg_2class_acc']}% (AUC={d2_res['logreg_2class_auc']}%) | RF Acc={d2_res['rf_2class_acc']}% (AUC={d2_res['rf_2class_auc']}%)")

    return {"d1_unsupervised": d1_summary, "d1_good_vs_no_auc": d1_auc, "d2_supervised": d2_res}


def main():
    with open(os.path.join(BENCH_DIR, "faircv_59.json"), "r", encoding="utf-8") as f:
        faircv_data = json.load(f)
    with open(os.path.join(BENCH_DIR, "screening_1000.json"), "r", encoding="utf-8") as f:
        screening_data = json.load(f)
    with open(os.path.join(BENCH_DIR, "jdfit_official_splits.json"), "r", encoding="utf-8") as f:
        jdfit_bundle = json.load(f)

    report = {
        "exp_a_faircv_zero_shot": run_exp_a(faircv_data),
        "exp_b_chinese_splits": run_exp_b(faircv_data),
        "exp_c_screening_80_20": run_exp_c(screening_data),
        "exp_d_jdfit_official": run_exp_d(jdfit_bundle),
    }

    out_file = os.path.join(BENCH_DIR, "benchmark_report.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n完整评测报告已保存至: {out_file}")


if __name__ == "__main__":
    main()
