
import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-20b"
)

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
QDRANT_COLLECTION = os.getenv(
    "QDRANT_COLLECTION",
    "bidsaarthi_tenders"
)

COMPANY_COLLECTION = os.getenv(
    "COMPANY_COLLECTION",
    "bidsaarthi_companies"
)

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "BAAI/bge-small-en-v1.5"
)

RERANKER_MODEL = os.getenv(
    "RERANKER_MODEL",
    "BAAI/bge-reranker-base"
)

# Cross-encoder logits at or above this value are kept. If too few
# chunks pass, the answer path falls back to the top two.
RERANK_SCORE_FLOOR = float(os.getenv("RERANK_SCORE_FLOOR", "0"))

# Max tokens the LLM may generate per call. gpt-oss is a reasoning model:
# its hidden "reasoning" tokens count against this limit too, so a small
# value truncates the JSON and causes OUTPUT_PARSING_FAILURE.
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", 8192))
LLM_REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "low")

# How many tender requirements are assessed per LLM call
ASSESSMENT_BATCH_SIZE = int(os.getenv("ASSESSMENT_BATCH_SIZE", 5))

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 500))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 100))

RETRIEVAL_TOP_K = int(
    os.getenv("RETRIEVAL_TOP_K", 15)
)

RERANK_TOP_N = int(
    os.getenv("RERANK_TOP_N", 5)
)

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing")

if not QDRANT_URL or not QDRANT_API_KEY:
    raise ValueError("Qdrant credentials are missing")