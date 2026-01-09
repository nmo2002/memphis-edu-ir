import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from A6_IR import search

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

TOP_K = 25  # set to None to dump all results

OUT_DIR = BASE / "evaluation_data"
OUT_DIR.mkdir(exist_ok=True)

def main():
    lines = []
    for qid, text in QUERIES.items():
        lines.append("=" * 60)
        lines.append(f"{qid}: {text}")
        for rank, (score, doc_id, url) in enumerate(search(text, top_k=TOP_K), 1):
            lines.append(f"{rank:2d}. {doc_id:>10}  score={score:.4f}  {url}")
    (OUT_DIR / "eval_raw_results.txt").write_text("\n".join(lines), encoding="utf-8")

if __name__ == "__main__":
    main()