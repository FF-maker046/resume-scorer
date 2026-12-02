"""
Fetch 3 completely unseen public resume datasets for strict Train/Test evaluation:
1. Meghdad-DTU/Resume_classification (official train=1738, test=497 across 24 categories)
2. netsol/resume-score-details (167 mismatch + 233 sampled match = 400 resume-JD scoring pairs)
3. SantoshDN/ai-resume-screening-dataset (1000 rows with Hire/Reject & independent AI Score)
"""
import json
import os
import random
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def curl_fetch(url: str, timeout: int = 20, retries: int = 3) -> str:
    last_err = ""
    for attempt in range(retries + 1):
        cmd = ["curl.exe", "-sS", "-L", "--max-time", str(timeout), url]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore")
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout
        last_err = r.stderr.strip()[:200]
        time.sleep(0.5 * (2 ** attempt))
    raise RuntimeError(f"curl failed for {url}: {last_err}")


def fetch_hf_pages(dataset: str, split: str, total: int, page_size: int = 100):
    rows = []
    for off in range(0, total, page_size):
        length = min(page_size, total - off)
        url = (
            f"https://datasets-server.huggingface.co/rows"
            f"?dataset={dataset}&config=default&split={split}&offset={off}&length={length}"
        )
        raw = curl_fetch(url, timeout=25)
        parsed = json.loads(raw)
        page_rows = [r["row"] for r in parsed.get("rows", [])]
        if not page_rows:
            break
        rows.extend(page_rows)
        time.sleep(0.12)
    return rows


def fetch_resume_classification_official():
    print("\n--- [1/3] Fetching Meghdad-DTU/Resume_classification (Official Train/Test) ---")
    train_raw = fetch_hf_pages("Meghdad-DTU/Resume_classification", "train", total=1738, page_size=100)
    test_raw = fetch_hf_pages("Meghdad-DTU/Resume_classification", "test", total=497, page_size=100)

    def _clean(rows):
        out = []
        for r in rows:
            txt = (r.get("Resume_str") or "").strip()
            cat = (r.get("Category") or "").strip()
            if len(txt) >= 20 and cat:
                out.append({"text": txt, "category": cat})
        return out

    train_clean = _clean(train_raw)
    test_clean = _clean(test_raw)
    bundle = {"train": train_clean, "test": test_clean}

    out_path = os.path.join(OUT_DIR, "unseen_resume_cls_official.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(bundle, f, ensure_ascii=False, indent=2)

    cats = set(x["category"] for x in train_clean)
    print(f"Saved official Resume_classification -> {out_path}")
    print(f"  Official train={len(train_clean)}, test={len(test_clean)}, categories={len(cats)}")
    return bundle


def _fetch_single_netsol_file(filename: str):
    url = f"https://huggingface.co/datasets/netsol/resume-score-details/resolve/main/{filename}"
    raw = curl_fetch(url, timeout=20, retries=3)
    obj = json.loads(raw)
    inp = obj.get("input", {})
    out = obj.get("output", {})
    scores = out.get("scores", {}) if isinstance(out, dict) else {}
    agg = scores.get("aggregated_scores", {}) if isinstance(scores, dict) else {}

    resume = (inp.get("resume") or "").strip() if isinstance(inp, dict) else ""
    jd = (inp.get("job_description") or "").strip() if isinstance(inp, dict) else ""
    macro_s = agg.get("macro_scores")
    micro_s = agg.get("micro_scores")

    if len(resume) < 30 or len(jd) < 30 or macro_s is None or micro_s is None:
        return None

    macro_val = float(macro_s)
    micro_val = float(micro_s)
    label = 1 if filename.startswith("match_") else 0
    return {
        "file": filename,
        "label": label,
        "resume": resume,
        "jd": jd,
        "macro_score": round(macro_val, 3),
        "micro_score": round(micro_val, 3),
        "avg_score": round(0.5 * (macro_val + micro_val), 3),
    }


def fetch_netsol_score_details():
    print("\n--- [2/3] Fetching netsol/resume-score-details (match vs mismatch + continuous scores) ---")
    tree_raw = curl_fetch("https://huggingface.co/api/datasets/netsol/resume-score-details/tree/main", timeout=20)
    tree = json.loads(tree_raw)
    all_files = [x["path"] for x in tree if isinstance(x, dict) and x.get("path", "").endswith(".json")]

    mismatch_files = sorted(f for f in all_files if f.startswith("mismatch_"))
    match_files = sorted(f for f in all_files if f.startswith("match_"))

    rng = random.Random(42)
    sampled_match = rng.sample(match_files, min(233, len(match_files)))
    target_files = mismatch_files + sampled_match
    print(f"  Probing {len(mismatch_files)} mismatch + {len(sampled_match)} match JSON files...")

    records = []
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(_fetch_single_netsol_file, fn): fn for fn in target_files}
        for fut in as_completed(futures):
            try:
                item = fut.result()
                if item is not None:
                    records.append(item)
            except Exception:
                pass

    records.sort(key=lambda x: x["file"])
    out_path = os.path.join(OUT_DIR, "unseen_netsol_score.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    lbl_dist = dict(Counter(x["label"] for x in records))
    print(f"Saved netsol/resume-score-details ({len(records)} valid pairs) -> {out_path}")
    print(f"  Label dist (1=match, 0=mismatch): {lbl_dist}")
    return records


def fetch_ai_resume_screening():
    print("\n--- [3/3] Fetching SantoshDN/ai-resume-screening-dataset (1000 rows) ---")
    raw_rows = fetch_hf_pages("SantoshDN/ai-resume-screening-dataset", "train", total=1000, page_size=100)

    cleaned = []
    for r in raw_rows:
        decision = (r.get("Recruiter Decision") or "").strip()
        if decision not in ("Hire", "Reject"):
            continue
        cleaned.append({
            "resume_id": r.get("Resume_ID"),
            "skills": (r.get("Skills") or "").strip(),
            "experience_years": float(r.get("Experience (Years)") or 0),
            "education": (r.get("Education") or "").strip(),
            "certifications": (r.get("Certifications") or "").strip(),
            "job_role": (r.get("Job Role") or "").strip(),
            "salary_expectation": float(r.get("Salary Expectation ($)") or 0),
            "projects_count": int(r.get("Projects Count") or 0),
            "decision": decision,
            "label": 1 if decision == "Hire" else 0,
            "ai_score": float(r.get("AI Score (0-100)") or 0),
        })

    out_path = os.path.join(OUT_DIR, "unseen_ai_screening.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(cleaned, f, ensure_ascii=False, indent=2)

    lbl_dist = dict(Counter(x["decision"] for x in cleaned))
    print(f"Saved ai-resume-screening ({len(cleaned)} rows) -> {out_path}")
    print(f"  Decision dist: {lbl_dist}")
    return cleaned


if __name__ == "__main__":
    fetch_resume_classification_official()
    fetch_netsol_score_details()
    fetch_ai_resume_screening()
    print("\nAll 3 unseen public datasets fetched cleanly!")
