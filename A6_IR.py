"""
A6 IR HW - Web Search UI (cosine-ranked tf-idf over memphis.edu)
Author: Nacim Osman

Runs a Flask web UI that loads the prebuilt inverted index (Assignment 4 format)
and crawl metadata to serve cosine-ranked tf-idf search results. Queries are
preprocessed with the Assignment 3 pipeline (stopwords + Porter stemming) so
they match the indexed vocabulary.

Usage:
  python A6_IR.py
  open http://localhost:5000/
"""

import functools
import json
import math
import threading
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from flask import Flask, request, render_template_string, send_from_directory

from A3_IR import load_stopwords, prepare_stopwords, preprocess
from A4_IR import load_index_json

# --- Backend helpers ---
BASE_DIR = Path(__file__).resolve().parent
INDEX_PATH = str(BASE_DIR / "inverted_index.json")
METADATA_PATH = str(BASE_DIR / "crawl_metadata.json")


@functools.lru_cache(maxsize=1)
def _stopwords() -> set:
    return prepare_stopwords(load_stopwords())


@functools.lru_cache(maxsize=1)
def _load_index() -> Tuple[Dict, Dict, Dict, int]:
    data = load_index_json(INDEX_PATH)
    terms = data["terms"]
    doc_meta = data["docs"]
    N = data["meta"]["doc_count"]
    idf = {t: math.log((N + 1) / (terms[t]["df"] + 1)) + 1.0 for t in terms}
    norms: Dict[str, float] = {}
    for term, info in terms.items():
        w_idf = idf[term]
        for doc_id, tf_raw in info["postings"]:
            w = (1.0 + math.log(tf_raw)) * w_idf
            norms[doc_id] = norms.get(doc_id, 0.0) + w * w
    norms = {d: math.sqrt(v) if v > 0 else 1.0 for d, v in norms.items()}
    return terms, norms, doc_meta, N


@functools.lru_cache(maxsize=1)
def _url_lookup() -> Dict[str, str]:
    with open(METADATA_PATH, "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    out = {}
    for doc_id, rec in meta.get("docs", {}).items():
        out[f"{doc_id}.txt"] = rec.get("url", "")
    return out


def preprocess_query(q: str) -> List[str]:
    return preprocess(q, _stopwords())


def search(query: str, top_k: int = 25) -> List[Tuple[float, str, str]]:
    tokens = preprocess_query(query)
    if not tokens:
        return []
    terms, norms, doc_meta, N = _load_index()
    q_tf: Dict[str, int] = {}
    for t in tokens:
        q_tf[t] = q_tf.get(t, 0) + 1
    idf = lambda t: math.log((N + 1) / (terms[t]["df"] + 1)) + 1.0
    q_weights = {t: (1.0 + math.log(tf)) * idf(t) for t, tf in q_tf.items() if t in terms}
    if not q_weights:
        return []
    q_norm = math.sqrt(sum(w * w for w in q_weights.values())) or 1.0
    scores: Dict[str, float] = {}
    for term, qw in q_weights.items():
        for doc_id, tf_raw in terms[term]["postings"]:
            dw = (1.0 + math.log(tf_raw)) * idf(term)
            scores[doc_id] = scores.get(doc_id, 0.0) + qw * dw
    urls = _url_lookup()
    ranked = []
    for doc_id, dot in scores.items():
        score = dot / (q_norm * norms.get(doc_id, 1.0))
        ranked.append((score, doc_id, urls.get(doc_id, doc_meta.get(doc_id, {}).get("path", ""))))
    ranked.sort(key=lambda x: x[0], reverse=True)
    return ranked[:top_k]


# --- Flask app + UI ---
app = Flask(__name__)

PAGE = r"""
<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>UofM IR Search</title>
  <style>
    :root {
      --blue: #0d3182;
      --blue-mid: #1348b3;
      --blue-dark: #0a255b;
      --gray: #888c8f;
      --accent: #9fcfff;
      --bg: radial-gradient(circle at 20% 20%, rgba(13,49,130,0.32), transparent 26%),
            radial-gradient(circle at 78% 12%, rgba(19,72,179,0.28), transparent 22%),
            #021326;
      --card: #0a1c34;
      --card-2: #0f2a46;
      --text: #e9f3ff;
      --muted: #c0c9d6;
    }
    body {
      margin: 0;
      min-height: 100vh;
      background: var(--bg);
      color: var(--text);
      font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 32px 16px;
    }
    .panel {
      width: min(960px, 100%);
      background: linear-gradient(135deg, rgba(10,30,53,0.92), rgba(10,30,53,0.86));
      border-radius: 16px;
      padding: 28px;
      box-shadow: 0 18px 60px rgba(0, 0, 0, 0.45);
      border: 1px solid rgba(159,207,255,0.08);
    }
    header {
      display: flex;
      align-items: center;
      gap: 14px;
      margin-bottom: 10px;
    }
    header img {
      height: 48px;
      width: auto;
      filter: drop-shadow(0 6px 12px rgba(0,0,0,0.45));
    }
    h1 {
      margin: 0;
      letter-spacing: 0.6px;
      font-weight: 800;
      font-size: 22px;
    }
    p.lead { margin: 4px 0 18px; color: var(--muted); }
    form { display: flex; gap: 12px; margin-bottom: 22px; }
    input[type="text"] {
      flex: 1;
      padding: 12px 14px;
      border-radius: 10px;
      border: 1px solid #173455;
      background: #0a1829;
      color: var(--text);
      font-size: 16px;
      outline: none;
    }
    input[type="text"]:focus { border-color: var(--accent); box-shadow: 0 0 0 3px rgba(159,207,255,0.18); }
    button {
      background: linear-gradient(135deg, var(--blue-mid), var(--accent));
      color: #031222;
      border: none;
      border-radius: 10px;
      padding: 12px 16px;
      font-weight: 700;
      cursor: pointer;
      transition: transform 120ms ease, box-shadow 120ms ease;
    }
    button:hover { transform: translateY(-1px); box-shadow: 0 10px 24px rgba(159,207,255,0.35); }
    table { width: 100%; border-collapse: collapse; }
    th, td { padding: 10px 8px; text-align: left; }
    th { color: var(--muted); font-weight: 600; }
    tr:nth-child(even) { background: rgba(255,255,255,0.02); }
    .score { color: var(--accent); font-variant-numeric: tabular-nums; }
    .url { color: #9fe1ff; text-decoration: none; }
    .url:hover { text-decoration: underline; }
    .empty { color: var(--muted); padding: 8px 0 4px; }
    .badge {
      display: inline-block;
      background: rgba(159,207,255,0.12);
      border: 1px solid rgba(159,207,255,0.3);
      color: var(--text);
      border-radius: 999px;
      padding: 4px 10px;
      font-size: 13px;
      margin: 6px 0 14px 6px;
    }
    .muted { color: var(--muted); }
    .pager {
      display: flex;
      gap: 8px;
      align-items: center;
      flex-wrap: wrap;
    }
    .pager a {
      display: inline-block;
      padding: 8px 12px;
      border-radius: 10px;
      background: rgba(159,207,255,0.08);
      color: var(--text);
      text-decoration: none;
      transition: background 120ms ease;
    }
    .pager a:hover {
      background: rgba(159,207,255,0.12);
    }
    .pager .muted {
      padding: 8px 12px;
      border-radius: 10px;
    }
  </style>
</head>
<body>
  <div class="panel">
    <header>
      <img src="/logo.png" alt="University of Memphis">
      <div>
        <h1>University of Memphis Search</h1>
        <p class="lead">Keyword search over the memphis.edu crawl with cosine-ranked tf-idf.</p>
      </div>
    </header>
    <div class="badge" style="display:block; margin: 4px 0 18px 0;">memphis.edu corpus | tf-idf cosine ranking</div>
    <form method="get" action="/">
      <input type="text" name="q" value="{{ q|e }}" placeholder="e.g. data science program" autofocus>
      <button type="submit">Search</button>
    </form>
    {% if error %}
      <div class="empty">Error: {{ error }}</div>
    {% elif q %}
      {% if results %}
        <div class="muted" style="margin-bottom:8px;">
          Showing {{ start_idx + 1 }}–{{ end_idx }} of {{ total }} results
        </div>
        <table>
          <thead><tr><th>#</th><th>Score</th><th>Doc ID</th><th>URL</th></tr></thead>
          <tbody>
          {% for score, doc_id, url in results %}
            <tr>
              <td class="muted">{{ loop.index0 + start_idx + 1 }}</td>
              <td>{{ "%.4f"|format(score) }}</td>
              <td class="muted">{{ doc_id }}</td>
              <td><a class="url" href="{{ url }}">{{ url }}</a></td>
            </tr>
          {% endfor %}
          </tbody>
        </table>
      {% else %}
        <p class="muted">No results matched your query.</p>
      {% endif %}
    {% endif %}
    {% if q and total_pages > 1 %}
      <div class="pager" style="margin-top:12px; display:flex; gap:8px; align-items:center; flex-wrap:wrap;">
        {% if page > 1 %}
          <a class="url" href="/?q={{ q|urlencode }}&page=1">« First</a>
          <a class="url" href="/?q={{ q|urlencode }}&page={{ page-1 }}">‹ Prev</a>
        {% endif %}
        {% for p in pages %}
          {% if p == '…' %}
            <span class="muted">…</span>
          {% elif p == page %}
            <span class="muted" style="font-weight:600;">{{ p }}</span>
          {% else %}
            <a class="url" href="/?q={{ q|urlencode }}&page={{ p }}">{{ p }}</a>
          {% endif %}
        {% endfor %}
        {% if page < total_pages %}
          <a class="url" href="/?q={{ q|urlencode }}&page={{ page+1 }}">Next ›</a>
          <a class="url" href="/?q={{ q|urlencode }}&page={{ total_pages }}">Last »</a>
        {% endif %}
        <form method="get" style="display:flex; gap:6px; align-items:center; margin-left:8px;">
          <input type="hidden" name="q" value="{{ q }}">
          <label class="muted" for="page-input">Go to</label>
          <input id="page-input" type="number" name="page" min="1" max="{{ total_pages }}" value="{{ page }}" style="width:64px; padding:4px; border-radius:6px; border:1px solid #2a3d5c; background:#0f1b30; color:#e8eef7;">
          <button type="submit" style="padding:4px 10px; border-radius:6px; border:1px solid #2a3d5c; background:#1f3c66; color:#e8eef7;">Go</button>
        </form>
      </div>
    {% endif %}
  </div>
</body>
</html>
"""


@app.route("/logo.png")
def logo_png():
    return send_from_directory(str(BASE_DIR), "logo.png")


@app.route("/logo.svg")
def logo_svg():
    # Backward-compatible path; serve the PNG if someone requests the old SVG URL.
    return send_from_directory(str(BASE_DIR), "logo.png")


def _warm_caches() -> None:
    """Load heavy data in the background so the first query isn't delayed."""
    try:
        _stopwords()
        _load_index()
        _url_lookup()
    except Exception:
        # If warming fails we still want the app to run; errors surface on demand.
        pass


@app.route("/", methods=["GET"])
def home():
    q = request.args.get("q", "").strip()
    try:
        page = int(request.args.get("page", 1) or 1)
    except ValueError:
        page = 1
    page = max(page, 1)
    per_page = 25
    start_idx = end_idx = total = 0
    total_pages = 1
    pages = []
    results = []
    error = ""

    if q:
        try:
            ranked = search(q, top_k=None)  # fetch all available results
            total = len(ranked)
            total_pages = max(1, math.ceil(total / per_page))
            page = min(page, total_pages)
            start_idx = (page - 1) * per_page
            end_idx = min(start_idx + per_page, total)
            results = ranked[start_idx:end_idx]

            if total_pages <= 9:
                pages = list(range(1, total_pages + 1))
            else:
                pages = [1, 2]
                mid_start = max(3, page - 1)
                mid_end = min(total_pages - 2, page + 1)
                if mid_start > 3:
                    pages.append("…")
                pages += list(range(mid_start, mid_end + 1))
                if mid_end < total_pages - 2:
                    pages.append("…")
                pages += [total_pages - 1, total_pages]
        except Exception as exc:
            error = f"Search failed: {exc}"

    return render_template_string(
        PAGE,
        q=q,
        results=results,
        error=error,
        page=page,
        total=total,
        total_pages=total_pages,
        start_idx=start_idx,
        end_idx=end_idx,
        pages=pages,
    )


if __name__ == "__main__":
    threading.Thread(target=_warm_caches, daemon=True).start()
    app.run(debug=False, host="0.0.0.0", port=5000)
