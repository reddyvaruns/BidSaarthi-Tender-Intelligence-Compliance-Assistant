import csv
import json
import math
import time
from pathlib import Path

import httpx

from app.rag import (
    retrieve_tender_documents,
    retrieve_company_documents,
    rerank_documents,
    split_tender_company_query,
    interleave_documents,
)


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
GROUND_TRUTH = BASE_DIR / "ground_truth.jsonl"
RESULTS_DIR = BASE_DIR / "results"

K = 5
CANDIDATE_K = 15

# Retry transient Qdrant/network failures instead of immediately
# terminating the complete evaluation.
MAX_RETRIES = 3
RETRY_DELAY_SECONDS = 2


# ============================================================
# GROUND-TRUTH LOADING AND VALIDATION
# ============================================================

def load_ground_truth():
    if not GROUND_TRUTH.exists():
        raise FileNotFoundError(
            f"Ground-truth file not found: {GROUND_TRUTH}"
        )

    dataset = []

    with GROUND_TRUTH.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {error}"
                ) from error

            if not isinstance(item, dict):
                raise TypeError(
                    f"Line {line_number} must contain a JSON object."
                )

            if not item.get("question"):
                raise ValueError(
                    f"Missing question on ground-truth line {line_number}."
                )

            dataset.append(item)

    if not dataset:
        raise ValueError("Ground-truth dataset is empty.")

    return dataset


def _normalize_sources(raw_sources):
    if isinstance(raw_sources, str):
        sources = raw_sources.split("+")
    elif isinstance(raw_sources, list):
        sources = raw_sources
    else:
        raise TypeError(
            "relevant_source must be a string or a list of strings."
        )

    sources = [str(source).strip() for source in sources if str(source).strip()]

    if not sources:
        raise ValueError("No relevant_source was provided.")

    return sources


def _normalize_page_segments(raw_pages):
    if isinstance(raw_pages, (int, float)):
        if isinstance(raw_pages, float) and not raw_pages.is_integer():
            raise ValueError(f"Page number must be an integer: {raw_pages}")
        return [str(int(raw_pages))]

    if isinstance(raw_pages, str):
        segments = [
            segment.strip()
            for segment in raw_pages.split(";")
            if segment.strip()
        ]
        if not segments:
            raise ValueError("relevant_page is empty.")
        return segments

    if isinstance(raw_pages, list):
        if not raw_pages:
            raise ValueError("relevant_page list is empty.")
        return [str(page).strip() for page in raw_pages]

    raise TypeError(
        "relevant_page must be an integer, string, or list. "
        f"Received: {type(raw_pages).__name__}"
    )


def _expand_page_segment(segment):
    """Convert '4' or '4-8' into one-based page numbers."""
    segment = str(segment).strip()

    try:
        if "-" in segment:
            parts = segment.split("-")
            if len(parts) != 2:
                raise ValueError

            start, end = (int(part.strip()) for part in parts)

            if start < 1 or end < start:
                raise ValueError

            return range(start, end + 1)

        page = int(segment)

        if page < 1:
            raise ValueError

        return [page]

    except ValueError as error:
        raise ValueError(
            f"Invalid page value '{segment}'. "
            "Use a positive page number or a range such as '4-8'."
        ) from error


def get_relevant_pages(item):
    """
    Supports both dataset formats:

    1. Legacy:
       {"relevant_source": "TND001+COMP001",
        "relevant_page": "5-6;3"}

    2. Current JSONL:
       {"tender_id": "TND001", "company_id": "COMP001",
        "relevant_pages": {"tender": [5, 6], "company": [3]}}
    """

    relevant_pages = set()

    # Current dataset format: source-specific page lists.
    page_map = item.get("relevant_pages")

    if isinstance(page_map, dict):
        source_fields = {
            "tender": item.get("tender_id"),
            "company": item.get("company_id"),
        }

        for source_type, raw_pages in page_map.items():
            if raw_pages in (None, []):
                continue

            source_id = source_fields.get(source_type)

            if not source_id:
                raise ValueError(
                    f"Missing {source_type}_id for question: "
                    f"{item.get('question') or item.get('user_input')}"
                )

            page_segments = _normalize_page_segments(raw_pages)

            for segment in page_segments:
                for page in _expand_page_segment(segment):
                    relevant_pages.add((str(source_id), page))

    else:
        # Backward compatibility with the original flat schema.
        raw_pages = item.get("relevant_page")
        raw_sources = item.get("relevant_source", "")

        if raw_pages is None:
            raise ValueError(
                "Missing relevant_pages (or legacy relevant_page) for "
                f"question: {item.get('question') or item.get('user_input')}"
            )

        sources = _normalize_sources(raw_sources)
        page_segments = _normalize_page_segments(raw_pages)

        if len(sources) == 1:
            source_segments = [
                (sources[0], segment) for segment in page_segments
            ]
        elif len(sources) == len(page_segments):
            source_segments = list(zip(sources, page_segments))
        else:
            raise ValueError(
                f"Source/page mismatch for question: "
                f"{item.get('question') or item.get('user_input')}. "
                f"Found {len(sources)} sources and "
                f"{len(page_segments)} page segments."
            )

        for source, segment in source_segments:
            for page in _expand_page_segment(segment):
                relevant_pages.add((source, page))

    if not relevant_pages:
        raise ValueError(
            "No relevant pages found for question: "
            f"{item.get('question') or item.get('user_input')}"
        )

    return relevant_pages


# ============================================================
# QDRANT RETRIEVAL WITH TRANSIENT-ERROR RETRIES
# ============================================================

def _is_transient_connection_error(error):
    """
    Recognize network/TLS timeout errors and Qdrant response errors.
    Do not retry ordinary programming errors or invalid filters.
    """
    current = error
    visited = set()

    while current is not None and id(current) not in visited:
        visited.add(id(current))

        class_name = type(current).__name__.lower()
        message = str(current).lower()

        if any(term in class_name for term in (
            "timeout",
            "connecterror",
            "connectionerror",
            "responsehandling",
            "transporterror",
        )):
            return True

        if isinstance(current, (httpx.TimeoutException, httpx.TransportError)):
            return True

        if any(term in message for term in (
            "handshake operation timed out",
            "connection timed out",
            "connection reset",
            "temporary failure",
            "name resolution",
        )):
            return True

        current = current.__cause__ or current.__context__

    return False


def call_with_retries(function, description):
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return function()

        except Exception as error:
            if not _is_transient_connection_error(error):
                raise

            if attempt == MAX_RETRIES:
                raise RuntimeError(
                    f"{description} failed after {MAX_RETRIES} attempts. "
                    "The Qdrant connection is still unavailable. "
                    "Check QDRANT_URL, network connectivity and the "
                    "Qdrant Cloud service."
                ) from error

            wait_seconds = RETRY_DELAY_SECONDS * (2 ** (attempt - 1))

            print(
                f"Temporary Qdrant/network error during {description}. "
                f"Retrying in {wait_seconds}s "
                f"({attempt}/{MAX_RETRIES})..."
            )
            time.sleep(wait_seconds)


def retrieve_documents(query, relevant_pages):
    tender_query, company_query = split_tender_company_query(query)
    sources = sorted({source for source, _ in relevant_pages})
    groups = []

    for source in sources:
        if source.startswith("TND"):
            retrieval_call = lambda source=source: retrieve_tender_documents(
                query=tender_query,
                tender_id=source,
                top_k=CANDIDATE_K,
            )

        elif source.startswith("COMP"):
            retrieval_call = lambda source=source: retrieve_company_documents(
                query=company_query,
                company_id=source,
                top_k=CANDIDATE_K,
            )

        else:
            raise ValueError(
                f"Unknown source ID '{source}'. "
                "Expected an ID beginning with TND or COMP."
            )

        source_docs = call_with_retries(
            retrieval_call,
            f"retrieval for source {source}",
        )

        groups.append(source_docs or [])

    # Alternate company and tender hits so the first source
    # cannot occupy every Precision@5 slot.
    return interleave_documents(groups)


# ============================================================
# PAGE-LEVEL RELEVANCE AND DEDUPLICATION
# ============================================================

def get_document_page_key(document):
    metadata = document.metadata or {}

    source_id = (
        metadata.get("tender_id")
        or metadata.get("company_id")
    )

    if source_id is None:
        return None

    page = metadata.get("page")

    if page is not None:
        # PyPDFLoader's page metadata is zero-based.
        page = int(page) + 1
    else:
        page = metadata.get("page_number")

        if page is None:
            return None

        # page_number is treated as already one-based.
        page = int(page)

    return str(source_id), page


def is_relevant(document, relevant_pages):
    page_key = get_document_page_key(document)

    if page_key is None:
        return False

    return page_key in relevant_pages


def unique_page_documents(documents):
    """
    Keep the first retrieved chunk for each source/page.
    Evaluation labels are page-level, so duplicate chunks from
    the same PDF page must not inflate the metrics.
    """
    unique_docs = []
    seen_pages = set()

    for document in documents:
        page_key = get_document_page_key(document)

        if page_key is None:
            continue

        if page_key in seen_pages:
            continue

        seen_pages.add(page_key)
        unique_docs.append(document)

    return unique_docs


# ============================================================
# EVALUATION METRICS
# ============================================================

def precision_at_k(docs, relevant_pages, k=K):
    if k <= 0:
        raise ValueError("k must be greater than zero.")

    page_docs = unique_page_documents(docs)

    relevant_count = sum(
        is_relevant(doc, relevant_pages)
        for doc in page_docs[:k]
    )

    # Standard P@k denominator remains k, even if fewer than k
    # documents were retrieved.
    return relevant_count / k


def recall_at_k(docs, relevant_pages, k=K):
    if not relevant_pages or k <= 0:
        return 0.0

    page_docs = unique_page_documents(docs)

    retrieved_relevant_pages = {
        get_document_page_key(doc)
        for doc in page_docs[:k]
        if is_relevant(doc, relevant_pages)
    }

    return len(retrieved_relevant_pages) / len(relevant_pages)


def reciprocal_rank(docs, relevant_pages):
    page_docs = unique_page_documents(docs)

    for rank, document in enumerate(page_docs, start=1):
        if is_relevant(document, relevant_pages):
            return 1.0 / rank

    return 0.0


def ndcg_at_k(docs, relevant_pages, k=K):
    if k <= 0:
        raise ValueError("k must be greater than zero.")

    page_docs = unique_page_documents(docs)

    relevance = [
        1 if is_relevant(doc, relevant_pages) else 0
        for doc in page_docs[:k]
    ]

    dcg = sum(
        rel / math.log2(rank + 1)
        for rank, rel in enumerate(relevance, start=1)
    )

    ideal_count = min(len(relevant_pages), k)

    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_count + 1)
    )

    return dcg / idcg if idcg else 0.0


def r_precision(docs, relevant_pages, k=K):
    """
    Hits inside the top k, divided by min(k, number of gold pages).

    A question with two gold pages can score at most 0.40 on
    Precision@5. This score is 1.0 when both of those pages are
    inside the top k.
    """
    if not relevant_pages or k <= 0:
        return 0.0

    page_docs = unique_page_documents(docs)
    relevant_count = sum(
        is_relevant(doc, relevant_pages)
        for doc in page_docs[:k]
    )
    denominator = min(k, len(relevant_pages))
    return relevant_count / denominator


def evaluate_metrics(docs, relevant_pages):
    return {
        "precision@5": precision_at_k(docs, relevant_pages),
        "r_precision": r_precision(docs, relevant_pages),
        "recall@5": recall_at_k(docs, relevant_pages),
        "mrr": reciprocal_rank(docs, relevant_pages),
        "ndcg@5": ndcg_at_k(docs, relevant_pages),
    }


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(results):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    summary = {}

    if results:
        for method in ("hybrid", "reranked"):
            summary[method] = {}

            for metric in (
                "precision@5",
                "r_precision",
                "recall@5",
                "mrr",
                "ndcg@5",
            ):
                summary[method][metric] = round(
                    sum(row[method][metric] for row in results)
                    / len(results),
                    4,
                )

    output = {
        "total_questions": len(results),
        "summary": summary,
        "details": results,
    }

    json_path = RESULTS_DIR / "retrieval_results.json"

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=4, ensure_ascii=False)

    csv_path = RESULTS_DIR / "retrieval_results.csv"

    fieldnames = [
        "question",
        "hybrid_precision",
        "hybrid_r_precision",
        "hybrid_recall",
        "hybrid_mrr",
        "hybrid_ndcg",
        "reranked_precision",
        "reranked_r_precision",
        "reranked_recall",
        "reranked_mrr",
        "reranked_ndcg",
    ]

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for row in results:
            writer.writerow({
                "question": row["question"],
                "hybrid_precision": row["hybrid"]["precision@5"],
                "hybrid_r_precision": row["hybrid"]["r_precision"],
                "hybrid_recall": row["hybrid"]["recall@5"],
                "hybrid_mrr": row["hybrid"]["mrr"],
                "hybrid_ndcg": row["hybrid"]["ndcg@5"],
                "reranked_precision": row["reranked"]["precision@5"],
                "reranked_r_precision": row["reranked"]["r_precision"],
                "reranked_recall": row["reranked"]["recall@5"],
                "reranked_mrr": row["reranked"]["mrr"],
                "reranked_ndcg": row["reranked"]["ndcg@5"],
            })

    return summary


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():
    dataset = load_ground_truth()
    results = []

    print(f"Loaded {len(dataset)} evaluation questions.")
    print(f"Retrieval candidate count: {CANDIDATE_K}")
    print(f"Metrics cutoff: {K}")

    for index, item in enumerate(dataset, start=1):
        query = item["question"]
        relevant_pages = get_relevant_pages(item)

        print(f"\n[{index}/{len(dataset)}] {query[:100]}")
        print(f"Relevant source pages: {len(relevant_pages)}")

        try:
            # 1. Hybrid retrieval
            hybrid_docs = retrieve_documents(query, relevant_pages)

            # 2. Cross-encoder reranking
            reranked_docs = rerank_documents(query, hybrid_docs)

            # Evaluate page-level results
            hybrid_scores = evaluate_metrics(
                hybrid_docs,
                relevant_pages,
            )

            reranked_scores = evaluate_metrics(
                reranked_docs,
                relevant_pages,
            )

        except Exception:
            # Preserve completed questions. Never replace a failed
            # retrieval with zero scores, because that would corrupt
            # the aggregate evaluation.
            save_results(results)
            print(
                f"\nEvaluation stopped at question {index}. "
                f"Completed results ({len(results)} questions) "
                f"were saved."
            )
            raise

        results.append({
            "question": query,
            "hybrid": hybrid_scores,
            "reranked": reranked_scores,
        })

        print(
            "Hybrid:   "
            f"P@5={hybrid_scores['precision@5']:.3f} | "
            f"R-Prec={hybrid_scores['r_precision']:.3f} | "
            f"R@5={hybrid_scores['recall@5']:.3f} | "
            f"MRR={hybrid_scores['mrr']:.3f} | "
            f"NDCG@5={hybrid_scores['ndcg@5']:.3f}"
        )

        print(
            "Reranked: "
            f"P@5={reranked_scores['precision@5']:.3f} | "
            f"R-Prec={reranked_scores['r_precision']:.3f} | "
            f"R@5={reranked_scores['recall@5']:.3f} | "
            f"MRR={reranked_scores['mrr']:.3f} | "
            f"NDCG@5={reranked_scores['ndcg@5']:.3f}"
        )

        # Save after every completed question as a checkpoint.
        save_results(results)

    summary = save_results(results)

    print("\n========== RETRIEVAL EVALUATION ==========")

    for method, scores in summary.items():
        print(f"\n{method.upper()}")

        for metric, score in scores.items():
            print(f"{metric}: {score:.4f}")

    print(f"\nCompleted questions: {len(results)}/{len(dataset)}")
    print(f"Results saved in: {RESULTS_DIR.resolve()}")
    print("==========================================")


if __name__ == "__main__":
    main()
