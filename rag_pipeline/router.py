import re

_PREFIX = r"(?:articles?|arts?\.?)\s*(?:no\.?|number|#)?\s*"
_NUM = r"\d{1,3}(?:\s*\(\s*\w{1,3}\s*\))*"
_LIST = rf"{_NUM}(?:\s*(?:,|and|&)\s*{_NUM})*"
_CITATION = re.compile(rf"\b{_PREFIX}({_LIST})", re.IGNORECASE)
_DIGITS = re.compile(r"\d{1,3}")
MAX_CITATIONS = 5


def parse_citations(question):
    """'Article 20' / 'Art. 76(2)' / 'articles 20 and 21' -> ['20', '21']"""
    seen, out = set(), []
    for m in _CITATION.finditer(question or ""):
        cleaned = re.sub(r"\(\s*\w{1,3}\s*\)", "", m.group(1))
        for n in _DIGITS.findall(cleaned):
            n = str(int(n))
            if n not in seen:
                seen.add(n)
                out.append(n)
    return out[:MAX_CITATIONS]