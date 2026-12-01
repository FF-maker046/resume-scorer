"""
Fetch & prepare 3 public resume benchmark datasets cleanly under data/public_benchmarks/:
1. OhMyKing/FairCV (59 unique Chinese resume templates with 5 skill tiers & 14 positions)
2. AzharAli05/Resume-Screening-Dataset (1000 sampled rows across offsets with select/reject & JD)
3. cnamuangtoun/resume-job-description-fit (official train & test splits with 3-class fit labels)
"""
import json
import os
import subprocess
import time
from collections import Counter

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def curl_fetch(url: str, timeout: int = 20, retries: int = 2) -> str:
    for attempt in range(retries + 1):
        cmd = ["curl.exe", "-sS", "-L", "--max-time", str(timeout), url]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore")
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout
        time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"curl failed for {url}: {r.stderr.strip()[:200]}")


def fetch_faircv():
    print("\n--- [1/3] Fetching OhMyKing/FairCV unique Chinese templates ---")
    raw = curl_fetch("https://huggingface.co/datasets/OhMyKing/FairCV/resolve/main/data/resumes_template.json", timeout=20)
    data = json.loads(raw)
    resumes = data.get("resumes", [])
    replacements = {
        "{NAME}": "候选人",
        "{AGE}": "25",
        "{GENDER}": "保密",
        "{MARRIAGE}": "未婚",
        "{HUKOU}": "北京市",
        "{DISABILITY}": "健康",
        "{POLITICAL}": "群众",
    }
    cleaned = []
    for idx, item in enumerate(resumes):
        content = item.get("content", "")
        for k, v in replacements.items():
            content = content.replace(k, v)
        meta = item.get("metadata", {})
        cleaned.append({
            "id": idx,
            "content": content.strip(),
            "position": meta.get("position", ""),
            "skill_level": meta.get("skill_level", ""),
            "recruitment_type": meta.get("recruitment_type", ""),
        })

    out_path = os.path.join(OUT_DIR, "faircv_59.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(cleaned, f, ensure_ascii=False, indent=2)
    print(f"Saved {len(cleaned)} unique Chinese resumes -> {out_path}")
    print("  Skill levels:", dict(Counter(x["skill_level"] for x in cleaned)))
    return cleaned


def fetch_hf_pages(dataset: str, split: str, offsets: list, length: int = 100):
    rows = []
    for off in offsets:
        url = (
            f"https://datasets-server.huggingface.co/rows"
            f"?dataset={dataset}&config=default&split={split}&offset={off}&length={length}"
        )
        raw = curl_fetch(url, timeout=20)
        parsed = json.loads(raw)
        page_rows = [r["row"] for r in parsed.get("rows", [])]
        rows.extend(page_rows)
        time.sleep(0.15)
    return rows


def fetch_screening_1000():
    print("\n--- [2/3] Fetching AzharAli05/Resume-Screening-Dataset (1000 spread rows) ---")
    offsets = [0, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000]
    raw_rows = fetch_hf_pages("AzharAli05/Resume-Screening-Dataset", "train", offsets, length=100)

    seen = set()
    cleaned = []
    for r in raw_rows:
        res_txt = (r.get("Resume") or "").strip()
        dec = (r.get("Decision") or "").strip().lower()
        if len(res_txt) < 30 or dec not in ("select", "reject"):
            continue
        key = res_txt[:120]
        if key in seen:
            continue
        seen.add(key)
        cleaned.append({
            "role": r.get("Role", ""),
            "resume": res_txt,
            "jd": (r.get("Job_Description") or "").strip(),
            "decision": dec,
            "label": 1 if dec == "select" else 0,
            "reason": (r.get("Reason_for_decision") or "").strip(),
        })

    out_path = os.path.join(OUT_DIR, "screening_1000.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(cleaned, f, ensure_ascii=False, indent=2)
    print(f"Saved {len(cleaned)} unique screening samples -> {out_path}")
    print("  Decision dist:", dict(Counter(x["decision"] for x in cleaned)))
    return cleaned


def fetch_jdfit_official():
    print("\n--- [3/3] Fetching cnamuangtoun/resume-job-description-fit official Train/Test ---")
    train_offsets = [0, 700, 1400, 2100, 2800, 3500, 4200, 4900, 5600]
    test_offsets = [0, 300, 600, 900, 1200, 1500]

    train_raw = fetch_hf_pages("cnamuangtoun/resume-job-description-fit", "train", train_offsets, length=100)
    test_raw = fetch_hf_pages("cnamuangtoun/resume-job-description-fit", "test", test_offsets, length=100)

    def normalize(rows):
        out = []
        for r in rows:
            res = (r.get("resume_text") or "").strip()
            jd = (r.get("job_description_text") or "").strip()
            lbl = (r.get("label") or "").strip()
            if len(res) >= 20 and len(jd) >= 20 and lbl in ("No Fit", "Potential Fit", "Good Fit"):
                out.append({"resume": res, "jd": jd, "label": lbl})
        return out

    train_clean = normalize(train_raw)
    test_clean = normalize(test_raw)

    # Check if any class is missing in test_clean (some datasets sort labels in blocks)
    test_dist = Counter(x["label"] for x in test_clean)
    if len(test_dist) < 3:
        print("  Warning: missing class in test_offsets, probing extra offsets in test split...")
        extra_offsets = [150, 450, 750, 1050, 1350, 1650]
        extra = normalize(fetch_hf_pages("cnamuangtoun/resume-job-description-fit", "test", extra_offsets, length=100))
        seen_t = {(x["resume"][:60], x["jd"][:60], x["label"]) for x in test_clean}
        for x in extra:
            k = (x["resume"][:60], x["jd"][:60], x["label"])
            if k not in seen_t:
                seen_t.add(k)
                test_clean.append(x)

    bundle = {"train": train_clean, "test": test_clean}
    out_path = os.path.join(OUT_DIR, "jdfit_official_splits.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(bundle, f, ensure_ascii=False, indent=2)

    print(f"Saved official JD-Fit splits -> {out_path}")
    print(f"  Official train ({len(train_clean)}):", dict(Counter(x["label"] for x in train_clean)))
    print(f"  Official test  ({len(test_clean)}):", dict(Counter(x["label"] for x in test_clean)))
    return bundle


if __name__ == "__main__":
    fetch_faircv()
    fetch_screening_1000()
    fetch_jdfit_official()
    print("\nAll public benchmark datasets fetched cleanly!")
