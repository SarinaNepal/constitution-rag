import json
from pathlib import Path
from rank_bm25 import BM25Okapi

import config
from text_utils import doc_tokens, tokenize

_model = None
_bm25 = None
_corpus = None


def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(config.EMBED_MODEL)
    return _model


def _get_corpus_and_bm25():
    global _corpus, _bm25
    if _corpus is None or _bm25 is None:
        path = Path(config.CORPUS_PATH)
        if not path.exists():
            raise FileNotFoundError(f"Corpus not found at '{path}'. Set CORPUS_PATH.")
        with open(path, "r", encoding="utf-8") as f:
            _corpus = json.load(f)
        _bm25 = BM25Okapi([doc_tokens(d) for d in _corpus])
    return _corpus, _bm25


def warmup():
    embed_query("warm up")
    _get_corpus_and_bm25()


def _article(d):
    return {
        "id": d.get("id"), "part_no": d.get("part_no"), "part_title": d.get("part_title"),
        "article_no": str(d.get("article_no", d.get("article_number"))), "title": d.get("title"),
        "text_en": d.get("text_en", d.get("text", d.get("content", ""))),
    }


# ---- dense ----
def embed_query(question):
    # e5 needs "query: " on queries; stored articles use "passage: "
    return _get_model().encode(f"query: {question}", normalize_embeddings=True).tolist()


def dense_search(query_vec, k=10):
    from db import get_conn, to_pgvector
    vec = to_pgvector(query_vec)
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, part_no, part_title, article_no, title, text_en,
                   1 - (embedding <=> %s::vector) AS similarity
            FROM articles
            WHERE embedding IS NOT NULL
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (vec, vec, k),
        )
        rows = cur.fetchall()
    return [
        {"id": r[0], "part_no": r[1], "part_title": r[2], "article_no": str(r[3]),
         "title": r[4], "text_en": r[5], "similarity": round(float(r[6]), 4)}
        for r in rows
    ]


def retrieve_dense(question, k=3):
    return dense_search(embed_query(question), k)


# ---- sparse ----
def retrieve_bm25(question, k=3):
    """Zero-score articles are dropped (old code returned arbitrary articles on no match)."""
    corpus, bm25 = _get_corpus_and_bm25()
    scores = bm25.get_scores(tokenize(question))
    top = [i for i in sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k] if scores[i] > 0]
    return [{**_article(corpus[i]), "bm25_score": round(float(scores[i]), 4)} for i in top]


# ---- fusion + confidence (pure functions) ----
def rrf_fuse(dense, bm25, k=3, rrf_k=config.RRF_K):
    registry, scores, d_rank, b_rank = {}, {}, {}, {}
    for rank, doc in enumerate(dense, start=1):
        a = doc["article_no"]
        scores[a] = scores.get(a, 0.0) + 1.0 / (rrf_k + rank)
        registry[a] = doc
        d_rank[a] = rank
    for rank, doc in enumerate(bm25, start=1):
        a = doc["article_no"]
        scores[a] = scores.get(a, 0.0) + 1.0 / (rrf_k + rank)
        registry.setdefault(a, doc)
        b_rank[a] = rank
    out = []
    for a in sorted(scores, key=lambda a: scores[a], reverse=True)[:k]:
        doc = dict(registry[a])
        doc.setdefault("similarity", None)      # no more "similarity: undefined" in the UI
        doc["rrf_score"] = round(scores[a], 5)
        doc["dense_rank"] = d_rank.get(a)
        doc["bm25_rank"] = b_rank.get(a)
        out.append(doc)
    return out


def assess_confidence(dense, bm25, fused):
    top = fused[0] if fused else None
    d_rank = top.get("dense_rank") if top else None
    b_rank = top.get("bm25_rank") if top else None
    agree = bool(d_rank and b_rank and d_rank <= 3 and b_rank <= 3)
    sims = [d["similarity"] for d in dense if d.get("similarity") is not None]
    top_sim = sims[0] if sims else None
    margin = (sims[0] - sims[1]) if len(sims) > 1 else None
    low, reasons = False, []
    if config.DENSE_SIM_MIN and top_sim is not None and top_sim < config.DENSE_SIM_MIN:
        low = True; reasons.append("low_dense_similarity")
    if config.MARGIN_MIN and margin is not None and margin < config.MARGIN_MIN:
        low = True; reasons.append("small_margin")
    return {"agree_top3": agree, "dense_top_sim": top_sim, "dense_margin": margin,
            "low_confidence": low, "reasons": reasons}


# ---- hybrid ----
def retrieve_with_confidence(question, k=3, candidate_pool=config.CANDIDATE_POOL, rrf_k=config.RRF_K):
    dense = retrieve_dense(question, k=candidate_pool)
    bm25 = retrieve_bm25(question, k=candidate_pool)
    fused = rrf_fuse(dense, bm25, k=k, rrf_k=rrf_k)
    return fused, assess_confidence(dense, bm25, fused)


def retrieve_hybrid(question, k=3, candidate_pool=config.CANDIDATE_POOL, rrf_k=config.RRF_K):
    return retrieve_with_confidence(question, k, candidate_pool, rrf_k)[0]


def retrieve_articles(question, k=3):
    return retrieve_hybrid(question, k=k)


# ---- exact lookup ----
def get_article_by_number(article_no):
    from db import get_conn
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT id, part_no, part_title, article_no, title, text_en FROM articles WHERE article_no = %s",
            (str(article_no),),
        )
        row = cur.fetchone()
    if row is None:
        return None
    return {"id": row[0], "part_no": row[1], "part_title": row[2], "article_no": str(row[3]),
            "title": row[4], "text_en": row[5]}