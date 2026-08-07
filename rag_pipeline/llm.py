import os
import config

_client = None


def build_prompt(question, articles):
    context = "\n\n".join(f"[Article {a['article_no']}] {a['title']}\n{a['text_en']}" for a in articles)
    return (
        "You explain Nepal's constitution to someone with no legal background.\n"
        "Use ONLY the article text below. Do not add outside facts, other articles, or advice.\n"
        "Write 3-4 plain-English sentences and cite the article like [Article N].\n"
        "If the text below does NOT answer the question, say so plainly in one sentence "
        "(e.g. 'The retrieved article does not appear to address this question') instead of guessing.\n\n"
        f"ARTICLE TEXT:\n{context}\n\n"
        f"QUESTION: {question}\n\n"
        "EXPLANATION:"
    )


def _get_client():
    global _client
    if _client is None:
        from google import genai
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        _client = genai.Client(api_key=key)
    return _client


def explain(question, articles):
    from google.genai import types
    resp = _get_client().models.generate_content(
        model=config.GEMINI_MODEL,
        contents=build_prompt(question, articles),
        config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=config.GEMINI_MAX_OUTPUT_TOKENS),
    )
    return (resp.text or "").strip()