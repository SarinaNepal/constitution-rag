import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
HERE = Path(__file__).resolve().parent

DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://localhost:5432/constitution_db")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "intfloat/multilingual-e5-large")
CORPUS_PATH = os.environ.get("CORPUS_PATH", str(HERE / "constitution_articles.json"))
EVAL_SET_PATH = os.environ.get("EVAL_SET_PATH", str(HERE / "eval_set.json"))

GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_MAX_OUTPUT_TOKENS = int(os.environ.get("GEMINI_MAX_OUTPUT_TOKENS", "400"))

RRF_K = int(os.environ.get("RRF_K", "60"))
CANDIDATE_POOL = int(os.environ.get("CANDIDATE_POOL", "10"))
TITLE_WEIGHT = int(os.environ.get("TITLE_WEIGHT", "3"))
CONTEXT_K = int(os.environ.get("CONTEXT_K", "1"))   # 1 = matches the paper

# 0 = check disabled. Uncalibrated until you choose values from your own data.
DENSE_SIM_MIN = float(os.environ.get("DENSE_SIM_MIN", "0"))
MARGIN_MIN = float(os.environ.get("MARGIN_MIN", "0"))
ABSTAIN_ON_LOW_CONFIDENCE = os.environ.get("ABSTAIN_ON_LOW_CONFIDENCE", "false").lower() == "true"

CORS_ORIGINS = [o.strip() for o in os.environ.get("CORS_ORIGINS", "http://localhost:5173").split(",") if o.strip()]
MAX_QUESTION_CHARS = 500
TOTAL_ARTICLES = 308

DISCLAIMER = (
    "Educational tool, not legal advice. Check the cited article against the official "
    "Constitution of Nepal and consult a qualified lawyer for real legal issues."
)