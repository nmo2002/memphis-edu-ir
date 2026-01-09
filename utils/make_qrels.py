import csv, json
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
SRC = BASE / "evaluation_data" / "auto_flags.csv"
OUT = BASE / "evaluation_data" / "qrels.json"

def main():
    rows = []
    with SRC.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "qid": r["qid"],
                "doc_id": r["doc_id"],
                "relevance": int(r.get("relevant", "0"))
            })
    OUT.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Wrote {OUT} ({len(rows)} entries)")

if __name__ == "__main__":
    main()