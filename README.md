# A6 IR - memphis.edu Search UI
Author: Nacim Osman

## Overview
- Flask search app (`A6_IR.py`) that loads the prebuilt inverted index and crawl metadata to serve cosine-ranked tf-idf results over the memphis.edu corpus.
- Reuses Assignment 3 preprocessing (`load_stopwords`, `prepare_stopwords`, `preprocess`) and Assignment 4 index loading (`load_index_json`) via imports, keeping one source of truth for text normalization and index format.
- Uses the Assignment 4 inverted index JSON (`inverted_index.json`) and crawl metadata (`crawl_metadata.json`) to recover document vectors and original URLs for display.
- Memphis-branded UI with optional `logo.png` in the header.

## Requirements
- Python 3.9+
- Install deps: `pip install -r requirements.txt`
- Files in the same directory: `A6_IR.py`, `A3_IR.py`, `A4_IR.py`, `crawl_metadata.json`, and optionally `logo.png`.
- `inverted_index.json` is intentionally gitignored because it is large; place a copy next to `A6_IR.py` before running.

## Commands
1. Run the web app:
   ```
   python A6_IR.py
   ```
2. Open in browser:
   ```
   http://localhost:5000/
   ```

## Outputs
- Ranked search results: scores, document IDs, and clickable URLs to the original memphis.edu pages.
- No additional files are written; the app reads the existing index/metadata in place.

## Notes
- First query will load the ~227 MB `inverted_index.json`; allow a few seconds and sufficient RAM.
- The app enforces OR semantics (documents containing at least one query term) and ranks with cosine tf-idf.
- If you customize paths or filenames, update the constants at the top of `A6_IR.py`.
