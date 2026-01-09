"""
A3 IR HW - Data Science page crawler + ranked Boolean
Author: Nacim Osman
"""

from urllib.request import Request, urlopen
from urllib.parse import urljoin, urlparse, urldefrag
from html.parser import HTMLParser
from collections import Counter, defaultdict
from html import unescape
import math
import re
from pathlib import Path

# --- Embedded Porter stemmer (no external NLP packages) ---
# Implementation based on the algorithm described by Martin Porter (1980).
# Reference: https://tartarus.org/martin/PorterStemmer/
class PorterStemmer:
    def __init__(self):
        self.vowels = set("aeiou")

    def _cons(self, w, i):
        ch = w[i]
        if ch in self.vowels:
            return False
        if ch == 'y':
            return i == 0 or not self._cons(w, i - 1)
        return True

    def _m(self, w):
        n, i, L = 0, 0, len(w)
        while True:
            if i >= L:
                return n
            if not self._cons(w, i):
                break
            i += 1
        i += 1
        while True:
            while i < L and self._cons(w, i):
                i += 1
            i += 1
            n += 1
            while i < L and not self._cons(w, i):
                i += 1
            i += 1
            if i >= L:
                return n

    def _vowel_in(self, s):
        return any((c in self.vowels) or c == 'y' for c in s)

    def _doublec(self, w):
        return len(w) >= 2 and w[-1] == w[-2] and self._cons(w, len(w) - 1)

    def _cvc(self, w):
        if len(w) < 3:
            return False
        c1 = self._cons(w, -1)
        v = not self._cons(w, -2)
        c0 = self._cons(w, -3)
        if c1 and v and c0:
            return w[-1] not in "wxy"
        return False

    def _replace(self, w, suf, rep, cond=None):
        if not w.endswith(suf):
            return w, False
        stem = w[: -len(suf)]
        if cond is None or cond(stem):
            return stem + rep, True
        return w, False

    def stem(self, word):
        if len(word) <= 2:
            return word
        w = word

        # Step 1a
        for suf, rep in (("sses", "ss"), ("ies", "i")):
            w2, done = self._replace(w, suf, rep)
            if done:
                w = w2
                break
        else:
            if w.endswith("ss"):
                pass
            elif w.endswith("s"):
                w = w[:-1]

        # Step 1b
        if w.endswith("eed"):
            stem = w[:-3]
            if self._m(stem) > 0:
                w = stem + "ee"
        else:
            changed = False
            for suf in ("ed", "ing"):
                if w.endswith(suf):
                    stem = w[: -len(suf)]
                    if self._vowel_in(stem):
                        w = stem
                        changed = True
                        break
            if changed:
                if w.endswith(("at", "bl", "iz")):
                    w += "e"
                elif self._doublec(w) and w[-1] not in "lsz":
                    w = w[:-1]
                elif self._m(w) == 1 and self._cvc(w):
                    w += "e"

        # Step 1c
        if w.endswith("y"):
            stem = w[:-1]
            if self._vowel_in(stem):
                w = stem + "i"

        # Step 2
        step2 = {
            "ational": "ate", "tional": "tion", "enci": "ence", "anci": "ance",
            "izer": "ize", "abli": "able", "alli": "al", "entli": "ent",
            "eli": "e", "ousli": "ous", "ization": "ize", "ation": "ate",
            "ator": "ate", "alism": "al", "iveness": "ive", "fulness": "ful",
            "ousness": "ous", "aliti": "al", "iviti": "ive", "biliti": "ble",
            "logi": "log"
        }
        for suf, rep in step2.items():
            w2, done = self._replace(w, suf, rep, lambda s: self._m(s) > 0)
            if done:
                w = w2
                break

        # Step 3
        step3 = {
            "icate": "ic", "ative": "", "alize": "al", "iciti": "ic",
            "ical": "ic", "ful": "", "ness": ""
        }
        for suf, rep in step3.items():
            w2, done = self._replace(w, suf, rep, lambda s: self._m(s) > 0)
            if done:
                w = w2
                break

        # Step 4
        step4 = ("al", "ance", "ence", "er", "ic", "able", "ible", "ant",
                 "ement", "ment", "ent", "ion", "ou", "ism", "ate", "iti",
                 "ous", "ive", "ize")
        for suf in step4:
            if w.endswith(suf):
                stem = w[: -len(suf)]
                if self._m(stem) > 1:
                    if suf == "ion":
                        if stem.endswith("s") or stem.endswith("t"):
                            w = stem
                    else:
                        w = stem
                break

        # Step 5a
        if w.endswith("e"):
            stem = w[:-1]
            m = self._m(stem)
            if m > 1 or (m == 1 and not self._cvc(stem)):
                w = stem

        # Step 5b
        if self._m(w) > 1 and self._doublec(w) and w.endswith("l"):
            w = w[:-1]
        return w

stemmer = PorterStemmer()

START_URL = "https://www.memphis.edu/datascience/"
STOPWORDS_PATH = Path(__file__).with_name("stopwords.txt")
STOP_URLS = [
    "https://www.cs.memphis.edu/~vrus/english.stopwords.txt",
    "http://www.cs.memphis.edu/~vrus/english.stopwords.txt",
]
STOPWORD_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

# --- html parsing ---
class TextAndLinks(HTMLParser):
    # pulls visible text and hrefs from html
    def __init__(self):
        super().__init__()
        self.in_script = False
        self.in_style = False
        self.text = []
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "script":
            self.in_script = True
        elif tag == "style":
            self.in_style = True
        elif tag == "a":
            for k, v in attrs:
                if k == "href" and v:
                    self.links.append(v)

    def handle_endtag(self, tag):
        if tag == "script":
            self.in_script = False
        elif tag == "style":
            self.in_style = False

    def handle_data(self, data):
        if not (self.in_script or self.in_style):
            # unescape HTML entities (e.g., &nbsp;)
            self.text.append(unescape(data))

# --- crawling ---
def fetch(url):
    # returns (final_url, text, content_type)
    req = Request(url, headers={"User-Agent": "ir-hw/1.0"})
    with urlopen(req, timeout=30) as resp:
        ctype = resp.headers.get_content_type()
        enc = resp.headers.get_content_charset() or "utf-8"
        return resp.geturl(), resp.read().decode(enc, "replace"), ctype

def same_site(u, root):
    return urlparse(u).netloc.endswith(urlparse(root).netloc)

def crawl_first_hop(start_url):
    # grabs main page and same-site links (first hop)
    docs = {}
    try:
        root_url, html, ct = fetch(start_url)
        if "html" not in ct:
            return {}
    except Exception:
        return {}

    p = TextAndLinks()
    p.feed(html)
    docs[root_url] = " ".join(p.text)

    for raw in p.links:
        u = urldefrag(urljoin(root_url, raw))[0]
        if not same_site(u, root_url):
            continue
        try:
            link_url, link_html, link_ct = fetch(u)
            if "html" in link_ct and link_url not in docs:
                q = TextAndLinks()
                q.feed(link_html)
                docs[link_url] = " ".join(q.text)
        except Exception:
            continue
    return docs

# --- preprocessing ---
def load_stopwords():
    raw: list[str] = []
    if STOPWORDS_PATH.exists():
        with STOPWORDS_PATH.open("r", encoding="utf-8") as fh:
            raw = [
                ln.strip().lower()
                for ln in fh
                if ln.strip() and not ln.lstrip().startswith("#")
            ]
    else:
        for url in STOP_URLS:
            try:
                req = Request(url, headers=STOPWORD_HEADERS)
                with urlopen(req, timeout=10) as resp:
                    text = resp.read().decode(resp.headers.get_content_charset() or "utf-8")
                raw = [
                    ln.strip().lower()
                    for ln in text.splitlines()
                    if ln.strip() and not ln.lstrip().startswith("#")
                ]
                if raw:
                    break
            except Exception:
                continue
    if not raw:
        raw = """a
about
after
again
against
all
am
an
and
any
are
as
at
be
because
been
before
being
below
between
both
but
by
could
did
do
does
doing
down
during
each
few
for
from
further
had
has
have
having
he
her
here
hers
herself
him
himself
his
how
i
if
in
into
is
it
its
itself
just
me
more
most
my
myself
no
nor
not
of
off
on
once
only
or
other
our
ours
ourselves
out
over
own
same
she
should
so
some
such
than
that
the
their
theirs
them
themselves
then
there
these
they
this
those
through
to
too
under
until
up
very
was
we
were
what
when
where
which
while
who
whom
why
with
you
your
yours
yourself
yourselves""".splitlines()
    out = set()
    for sw in raw:
        out.update(tok for tok in normalize_text(sw))
    return out

URL_RE = re.compile(
    r"(https?://\S+|www\.\S+|mailto:\S+|\b[\w\.-]+\.(?:com|org|net|edu|gov|io|co|us|uk)\b\S*)",
    re.IGNORECASE,
)

def strip_urls(text):
    return URL_RE.sub(" ", text)

def normalize_text(text):
    # lowercase and keep only a–z chunks; drops digits/punct
    return re.findall(r"[a-z]+", text.lower())

def prepare_stopwords(raw_stops):
    # kept for clarity; already normalized in load_stopwords
    normed = set()
    for sw in raw_stops:
        for tok in normalize_text(sw):
            normed.add(tok)
    return normed

def preprocess(text, stops):
    # strip urls -> tokenize -> stopword filter -> Porter stem
    text = strip_urls(text)
    toks = normalize_text(text)
    return [stemmer.stem(w) for w in toks if w and w not in stops]

# --- indexing + weights ---
def build_index(docs, stops):
    postings = defaultdict(lambda: defaultdict(int))
    for u, text in docs.items():
        c = Counter(preprocess(text, stops))
        for t, cnt in c.items():
            postings[t][u] = cnt

    N = len(docs)
    df = {t: len(postings[t]) for t in postings}
    weights = defaultdict(dict)
    norm_sq = defaultdict(float)

    for t, plist in postings.items():
        idf = math.log((N + 1) / (df[t] + 1)) + 1.0
        for d, cnt in plist.items():
            tf = 1.0 + math.log(cnt)
            w = tf * idf
            weights[t][d] = w
            norm_sq[d] += w * w

    norms = {d: math.sqrt(v) if v > 0 else 1.0 for d, v in norm_sq.items()}
    return postings, df, N, weights, norms

def score_term(term, doc, weights, norms):
    # normalized tf-idf weight (0..1)
    w = weights.get(term, {}).get(doc, 0.0)
    n = norms.get(doc, 1.0) or 1.0
    return w / n if w > 0 else 0.0

# --- boolean + ranking ---
def and_p(vals, p=2.0):
    return 1.0 - (sum((1.0 - v) ** p for v in vals) / len(vals)) ** (1.0 / p) if vals else 0.0

def or_p(vals, p=2.0):
    return (sum(v ** p for v in vals) / len(vals)) ** (1.0 / p) if vals else 0.0

def not1(x):
    return 1.0 - x

def tokenize_query(q: str):
    q = q.replace("(", " ( ").replace(")", " ) ")
    toks = [t for t in q.split() if t]
    return [t.upper() if t.upper() in ("AND", "OR", "NOT", "(", ")") else t for t in toks]

def infix_to_rpn(tokens):
    prec = {"NOT": 3, "AND": 2, "OR": 1}
    out, ops = [], []
    for t in tokens:
        if t in ("AND", "OR", "NOT"):
            while ops and ops[-1] in prec and prec[ops[-1]] >= prec[t]:
                out.append(ops.pop())
            ops.append(t)
        elif t == "(":
            ops.append(t)
        elif t == ")":
            while ops and ops[-1] != "(":
                out.append(ops.pop())
            if ops and ops[-1] == "(":
                ops.pop()
        else:
            out.append(t)
    while ops:
        out.append(ops.pop())
    return out

def eval_query_rpn(rpn, doc, weights, norms, stops, p=2.0):
    stack = []
    for tok in rpn:
        if tok == "AND":
            b, a = stack.pop(), stack.pop()
            stack.append(and_p([a, b], p))
        elif tok == "OR":
            b, a = stack.pop(), stack.pop()
            stack.append(or_p([a, b], p))
        elif tok == "NOT":
            a = stack.pop()
            stack.append(not1(a))
        else:
            term = stemmer.stem(tok.lower())
            if term in stops:
                stack.append(0.0)
            else:
                stack.append(min(1.0, score_term(term, doc, weights, norms)))
    return stack[-1] if stack else 0.0

# --- main ---
def main():
    raw_stops = load_stopwords()
    stops = prepare_stopwords(raw_stops)

    docs = crawl_first_hop(START_URL)
    if not docs:
        print("no html documents found")
        return

    postings, df, N, weights, norms = build_index(docs, stops)

    # --- problem 1 ---
    # print the table first
    print("term                    total_tf  doc_freq")
    print("------------------------------------------")
    for t in sorted(postings):
        total_tf = sum(postings[t].values())
        print(f"{t:<24} {total_tf:>8} {len(postings[t]):>8}")

    # then the summary below the table
    print("\nsummary")
    print(f"documents: {len(docs)}")
    print(f"vocab size: {len(postings)}")

    # --- problem 2 ---
    query = "(data AND science) OR (program AND research) NOT fee"
    p = 2.0
    tokens = tokenize_query(query)
    rpn = infix_to_rpn(tokens)

    candidates = set()
    for plist in postings.values():
        candidates.update(plist.keys())

    scored = []
    for d in candidates:
        s = eval_query_rpn(rpn, d, weights, norms, stops, p)
        if s > 0:
            scored.append((s, d))
    scored.sort(reverse=True)

    print("\n--- ranked boolean results ---")
    for rank, (s, d) in enumerate(scored[:10], 1):
        print(f"{rank:>2}. {s:.3f}  {d}")

if __name__ == "__main__":
    main()