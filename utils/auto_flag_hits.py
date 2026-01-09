import sys, re
from pathlib import Path
from urllib.parse import urlparse

BASE = Path(__file__).resolve().parent.parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from A6_IR import search, preprocess_query

# pool depth for qrels
TOP_K = 100  # was 25 / None; use 100 to build the judged pool
PREPROC_DIR = BASE / "preprocessed_files"
OUT_PATH = BASE / "evaluation_data" / "auto_flags.csv"
OUT_PATH.parent.mkdir(exist_ok=True)
WINDOW_SIZE = 6

QUERIES = {
    "q1": "Data Science Center director",
    "q2": "President of the university",
    "q3": "Plagiarism Policy",
    "q4": "Learner Data Institute",
    "q5": "International student office",
    "q6": "Computer Science admissions",
    "q7": "What is the mascot of the University of Memphis?",
    "q8": "College of Arts and Sciences Dean",
    "q9": "Guidelines for Generative AI use for learning",
    "q10": "to be or not to be",
}

def load_tokens_list(doc_id: str) -> list[str]:
    fname = doc_id if doc_id.endswith(".txt") else f"{doc_id}.txt"
    path = PREPROC_DIR / fname
    if not path.exists():
        return []
    txt = path.read_text(encoding="utf-8", errors="ignore")
    return [t for t in re.split(r"\s+", txt.lower()) if t]

def url_terms(url: str) -> set[str]:
    parts = urlparse(url)
    tokens = re.split(r"[^a-z0-9]+", (parts.netloc + " " + parts.path).lower())
    return {t for t in tokens if t}

def has_window(tokens: list[str], q_terms: set[str], width: int) -> int:
    if not q_terms or not tokens:
        return 0
    n = len(tokens)
    for i in range(n):
        if q_terms.issubset(set(tokens[i : i + width])):
            return 1
    return 0

def has_bigram(tokens: list[str], q_tokens: list[str]) -> int:
    bigrams = [" ".join(q_tokens[i : i + 2]) for i in range(len(q_tokens) - 1)]
    if not bigrams:
        return 0
    text = " ".join(tokens)
    return int(any(bg in text for bg in bigrams))

def main():
    rows = ["qid,rank,doc_id,score,body_hits,body_terms,url_hits,url_terms,body_pct,url_pct,contains_all,bigram_hit,window_hit,relevant,url"]
    auto_rel = {qid: [] for qid in QUERIES}
    for qid, text in QUERIES.items():
        q_tokens = preprocess_query(text)
        q_terms = set(q_tokens)
        for rank, (score, doc_id, url) in enumerate(search(text, top_k=TOP_K), 1):
            body_list = load_tokens_list(doc_id)
            body_set = set(body_list)
            url_set = url_terms(url)

            body_hits = sorted(q_terms & body_set)
            url_hits = sorted(q_terms & url_set)

            body_pct = (len(body_hits) / len(q_terms) * 100) if q_terms else 0.0
            url_pct = (len(url_hits) / len(q_terms) * 100) if q_terms else 0.0
            contains_all = int(bool(q_terms) and q_terms.issubset(body_set | url_set))
            bigram_hit = has_bigram(body_list, q_tokens)
            window_hit = has_window(body_list, q_terms, WINDOW_SIZE)

            relevant = int(bool(contains_all or bigram_hit or window_hit))

            if relevant:
                auto_rel[qid].append((rank, doc_id, score, url))

            rows.append(
                f"{qid},{rank},{doc_id},{score:.4f},"
                f"{len(body_hits)},\"{body_hits}\",{len(url_hits)},\"{url_hits}\","
                f"{body_pct:.1f},{url_pct:.1f},{contains_all},"
                f"{bigram_hit},{window_hit},{relevant},{url}"
            )
    OUT_PATH.write_text("\n".join(rows), encoding="utf-8")
    print(f"Wrote {OUT_PATH}\nAuto-flagged relevant (heuristic):")
    for qid, items in auto_rel.items():
        if not items:
            continue
        print(f"{qid}:")
        for rank, doc_id, score, url in items:
            print(f"  #{rank} {doc_id} score={score:.4f} {url}")

if __name__ == "__main__":
    main()