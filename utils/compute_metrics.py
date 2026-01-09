import sys, json, csv
from pathlib import Path
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent.parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from A6_IR import search

OUT_DIR = BASE / "evaluation_data"
OUT_DIR.mkdir(exist_ok=True)
QRELS_PATH = OUT_DIR / "qrels.json"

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
TOP_K = 25  # eval cutoff (keep qrels built from a deeper pool, e.g., 100)

def load_qrels(path: Path) -> dict[str, set[str]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    qrels: dict[str, set[str]] = {}
    for row in data:
        if int(row.get("relevance", 0)) == 1:
            qrels.setdefault(row["qid"], set()).add(row["doc_id"])
    return qrels

def precision_recall_curve(hits: list[str], rel: set[str]):
    tp = 0
    precisions, recalls = [], []
    for i, d in enumerate(hits, 1):
        if d in rel:
            tp += 1
        precisions.append(tp / i)
        recalls.append(tp / len(rel) if rel else 0.0)
    return precisions, recalls

def interpolated_11pt(precisions, recalls):
    levels = [r / 10 for r in range(11)]
    interp = []
    for r in levels:
        max_p = max((p for p, rc in zip(precisions, recalls) if rc >= r), default=0.0)
        interp.append(max_p)
    return levels, interp

def main():
    qrels = load_qrels(QRELS_PATH)
    summary, curves = [], []

    for qid, qtext in QUERIES.items():
        rel = qrels.get(qid, set())
        results = search(qtext, top_k=TOP_K)
        hits = [doc_id for _, doc_id, _ in results]

        precisions, recalls = precision_recall_curve(hits, rel)
        levels, interp = interpolated_11pt(precisions, recalls)

        tp = sum(1 for d in hits if d in rel)
        fp = len(hits) - tp
        fn = len(rel) - tp
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        p10 = precisions[9] if len(precisions) >= 10 else (precisions[-1] if precisions else 0)

        summary.append({
            "qid": qid,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "p_at_10": p10,
            "retrieved": len(hits),
            "relevant_found": tp,
            "relevant_total": len(rel)
        })
        curves.append((qid, levels, interp))

    # per-query plot
    for qid, levels, interp in curves:
        plt.plot(levels, interp, marker="o", alpha=0.6, label=qid)
    plt.xlabel("Recall")
    plt.ylabel("Interpolated Precision")
    plt.title("11-Point Interpolated PR (per query)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "pr_curve_per_query.png")
    plt.close()

    # macro plot
    macro_interp = [sum(c[2][i] for c in curves) / len(curves) for i in range(11)]
    levels = [r / 10 for r in range(11)]
    plt.plot(levels, macro_interp, marker="o", color="black", linewidth=2, label="macro")
    plt.xlabel("Recall")
    plt.ylabel("Interpolated Precision")
    plt.title("11-Point Interpolated PR (macro)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "pr_curve_macro.png")
    plt.close()

    # summary CSV
    with (OUT_DIR / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    macro_p = sum(s["precision"] for s in summary) / len(summary)
    macro_r = sum(s["recall"] for s in summary) / len(summary)
    macro_f1 = sum(s["f1"] for s in summary) / len(summary)
    print(f"Macro P={macro_p:.3f} R={macro_r:.3f} F1={macro_f1:.3f}")
    print("Wrote metrics.csv, pr_curve_per_query.png, pr_curve_macro.png")

if __name__ == "__main__":
    main()