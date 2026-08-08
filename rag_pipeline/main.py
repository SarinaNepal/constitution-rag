import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import config
import llm
from retrieve import get_article_by_number, retrieve_with_confidence, warmup
from router import parse_citations

log = logging.getLogger("articlewise")


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        warmup()                     # load the encoder once, not on the first user request
    except Exception as e:
        log.warning("warmup failed: %s", e)
    yield


app = FastAPI(title="ArticleWise - Nepal Constitution Chatbot", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=config.CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"])


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=config.MAX_QUESTION_CHARS)


class ArticleRequest(BaseModel):
    article_no: str = Field(min_length=1, max_length=10)


def _verbatim(a):
    return {k: a[k] for k in ("article_no", "title", "part_no", "part_title", "text_en")}


@app.get("/health")
def health():
    return {"status": "ok", "llm_model": config.GEMINI_MODEL}


@app.post("/ask")
def ask(req: AskRequest):
    question = req.question.strip()

    # Path 1: explicit citation -> exact DB lookup. No embedding model, no LLM.
    cited = parse_citations(question)
    if cited:
        found = [a for a in (get_article_by_number(n) for n in cited) if a]
        if not found:
            raise HTTPException(404, f"Article {', '.join(cited)} not found "
                                     f"(the Constitution has Articles 1-{config.TOTAL_ARTICLES}).")
        return {
            "question": question, "route": "exact",
            "exact_text": _verbatim(found[0]),
            "matched_articles": [_verbatim(a) for a in found],
            "simplified_explanation": None, "explanation_error": None,
            "confidence": {"low_confidence": False, "reasons": []},
            "disclaimer": config.DISCLAIMER,
        }

    # Path 2: hybrid retrieval + grounded explanation.
    results, conf = retrieve_with_confidence(question, k=max(3, config.CONTEXT_K))
    if not results:
        raise HTTPException(404, "No matching articles found. Try rephrasing your question.")

    explanation, error = None, None
    if conf["low_confidence"] and config.ABSTAIN_ON_LOW_CONFIDENCE:
        error = "Not confident enough to explain; showing candidate articles only."
    else:
        try:
            explanation = llm.explain(question, results[: config.CONTEXT_K])
        except Exception as e:       # still return the verbatim text if Gemini fails
            log.warning("explanation failed: %s", e)
            error = "The explanation service is unavailable; the exact article text is shown below."

    return {
        "question": question, "route": "semantic",
        "exact_text": _verbatim(results[0]),
        "matched_articles": [{**_verbatim(r), "similarity": r.get("similarity"), "rrf_score": r.get("rrf_score")}
                             for r in results],
        "simplified_explanation": explanation, "explanation_error": error,
        "confidence": conf, "disclaimer": config.DISCLAIMER,
    }


@app.post("/article")
def article(req: ArticleRequest):
    result = get_article_by_number(req.article_no.strip())
    if not result:
        raise HTTPException(404, f"Article {req.article_no} not found.")
    return _verbatim(result)