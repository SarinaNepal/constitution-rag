import json
import math


def load_eval_set(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    for i, row in enumerate(data):
        if "question" not in row or ("correct_article_no" not in row and "gold_articles" not in row):
            raise ValueError(f"eval row {i} needs 'question' and 'correct_article_no' or 'gold_articles'")
    return data


def gold_set(row):
    g = row.get("gold_articles", row.get("correct_article_no"))
    if isinstance(g, (list, tuple, set)):
        return {str(x).strip() for x in g}
    return {str(g).strip()}


def first_hit_rank(ranked, gold):
    for i, a in enumerate(ranked, start=1):
        if str(a).strip() in gold:
            return i
    return None


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (centre - half, centre + half)


def summarize(ranks, ks=(1, 3)):
    n, kmax = len(ranks), max(ks)
    out = {"n": n}
    for k in ks:
        hits = sum(1 for r in ranks if r is not None and r <= k)
        out[f"hit@{k}"] = hits / n if n else 0.0
        out[f"hits@{k}"] = hits
        out[f"ci@{k}"] = wilson(hits, n)
    out[f"mrr@{kmax}"] = (sum(1 / r for r in ranks if r is not None and r <= kmax) / n) if n else 0.0
    return out


def percentile(data, q):
    if not data:
        return float("nan")
    s = sorted(data)
    idx = (len(s) - 1) * q
    lo, hi = int(math.floor(idx)), int(math.ceil(idx))
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def cohens_kappa(a, b):
    """(observed, expected, kappa). kappa is None when undefined (no label variation)."""
    assert len(a) == len(b)
    n = len(a)
    if n == 0:
        return 0.0, 0.0, None
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in set(a) | set(b))
    return po, pe, (None if pe >= 1.0 else (po - pe) / (1 - pe))