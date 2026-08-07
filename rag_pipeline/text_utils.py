import re
from nltk.stem import PorterStemmer
from config import TITLE_WEIGHT

# Negations ("not", "no", "without") are deliberately kept: they carry legal meaning.
STOPWORDS = frozenset(
    "a an the of to in on or and is are be by for with what which who how can do does if i my me "
    "it its that this at as from under into any have has there their than then about when where why".split()
)
_TOKEN = re.compile(r"[a-z0-9]+")
_stemmer = PorterStemmer()
_cache: dict = {}


def _stem(w):
    s = _cache.get(w)
    if s is None:
        s = _cache[w] = _stemmer.stem(w)
    return s


def tokenize(text):
    return [_stem(w) for w in _TOKEN.findall((text or "").lower()) if w not in STOPWORDS]


def doc_tokens(doc, title_weight=TITLE_WEIGHT):
    body = doc.get("text_en", doc.get("text", doc.get("content", "")))
    toks = tokenize(f"{doc.get('part_title', '')} {body}")
    toks += tokenize(doc.get("title", "")) * max(1, title_weight)
    return toks