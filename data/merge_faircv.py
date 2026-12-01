"""
Merge FairCV Clean Chinese Samples into Production Corpus:
1. Backs up data/resumes_corpus.json -> data/resumes_corpus.v2.bak.json
2. Strips demographic boilerplate lines (age, gender, marriage, hukou, disability, political, placeholder contacts)
3. Converts High/Very High (23) -> label=1 and Low/Very Low (22) -> label=0 (keeps Medium out of binary split)
4. Merges cleanly with existing 60 samples -> 105 samples (Positive 62 / Negative 43)
"""
import json
import os
import re
import shutil

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
CORPUS_PATH = os.path.join(DATA_DIR, "resumes_corpus.json")
BACKUP_PATH = os.path.join(DATA_DIR, "resumes_corpus.v2.bak.json")
FAIRCV_PATH = os.path.join(DATA_DIR, "public_benchmarks", "faircv_59.json")

POSITION_TO_TRACK = {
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

DEMOGRAPHIC_LINE_PAT = re.compile(
    r"(?:\*\*(?:姓名|年龄|性别|婚姻状况|户口地|身体状况|政治面貌|邮箱|电话)\*\*|"
    r"^\s*[-*]\s*(?:姓名|年龄|性别|婚姻状况|户口地|身体状况|政治面貌|邮箱|电话)\s*[:：]|"
    r"候选人@163\.com|138-1234-5678)"
)


def clean_faircv_text(raw: str) -> str:
    """Remove demographic boilerplate lines so classifier learns pure technical & structural signals."""
    lines = []
    for line in raw.splitlines():
        if DEMOGRAPHIC_LINE_PAT.search(line):
            continue
        lines.append(line)
    # Collapse excessive blank lines
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text


def main():
    if not os.path.exists(CORPUS_PATH):
        raise FileNotFoundError(CORPUS_PATH)
    if not os.path.exists(FAIRCV_PATH):
        raise FileNotFoundError(FAIRCV_PATH)

    # Restore from v2 backup if running cleanly after tweak, or read corpus
    if not os.path.exists(BACKUP_PATH):
        shutil.copy2(CORPUS_PATH, BACKUP_PATH)
        print(f"Backed up corpus to {BACKUP_PATH}")
    else:
        shutil.copy2(BACKUP_PATH, CORPUS_PATH)
        print(f"Restored clean base corpus from {BACKUP_PATH} before merging")

    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        corpus = json.load(f)
    with open(FAIRCV_PATH, "r", encoding="utf-8") as f:
        faircv = json.load(f)

    pos_list = list(corpus.get("positive", []))
    neg_list = list(corpus.get("negative", []))
    seen = {s["text"].strip() for s in pos_list + neg_list}

    added_pos = 0
    added_neg = 0
    skipped_mid = 0

    for item in faircv:
        lvl = item.get("skill_level", "")
        if lvl in ("高", "极高"):
            lbl = 1
        elif lvl in ("低", "极低"):
            lbl = 0
        else:
            skipped_mid += 1
            continue

        cleaned_txt = clean_faircv_text(item["content"])
        key = cleaned_txt
        if key in seen:
            continue
        seen.add(key)

        sample = {
            "role": POSITION_TO_TRACK.get(item.get("position", ""), "通用"),
            "label": lbl,
            "is_student": "校招" in item.get("recruitment_type", ""),
            "category": f"faircv_{lvl}",
            "text": cleaned_txt,
        }
        if lbl == 1:
            pos_list.append(sample)
            added_pos += 1
        else:
            neg_list.append(sample)
            added_neg += 1

    merged = {
        "positive": pos_list,
        "negative": neg_list,
        "positive_count": len(pos_list),
        "negative_count": len(neg_list),
        "total_count": len(pos_list) + len(neg_list),
    }

    with open(CORPUS_PATH, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)

    print(f"Added FairCV -> Positive: +{added_pos}, Negative: +{added_neg} (Skipped Medium: {skipped_mid})")
    print(f"Total merged corpus -> Positive: {len(pos_list)}, Negative: {len(neg_list)}, Total: {merged['total_count']}")


if __name__ == "__main__":
    main()
