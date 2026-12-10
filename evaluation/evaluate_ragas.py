import json
import sys
from pathlib import Path

import pandas as pd
from ragas.run_config import RunConfig

# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

sys.path.insert(0, str(PROJECT_ROOT))

GROUND_TRUTH_FILE = BASE_DIR / "ragas_ground_truth.jsonl"

RESULTS_DIR = BASE_DIR / "results"

CANDIDATE_K = 15


# ============================================================
# 2. IMPORT EXISTING BIDSAARTHI COMPONENTS
# ============================================================

from app.rag import (
    retrieve_tender_documents,
    retrieve_company_documents,
    rerank_documents,
    build_context,
    rag_chain,
    llm,
    embeddings,
    split_tender_company_query,
    interleave_documents,
    prepare_answer_documents,
)


# ============================================================
# 3. RAGAS IMPORTS
# ============================================================

from ragas import EvaluationDataset, evaluate

from ragas.llms import LangchainLLMWrapper

from ragas.embeddings import LangchainEmbeddingsWrapper

from ragas.metrics import (
    Faithfulness,
    ResponseRelevancy,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
    AnswerCorrectness,
    NoiseSensitivity
)


# ============================================================
# 4. LOAD GROUND TRUTH
# ============================================================

def load_ground_truth():

    if not GROUND_TRUTH_FILE.exists():
        raise FileNotFoundError(
            f"Ground truth file not found: {GROUND_TRUTH_FILE}"
        )

    dataset = []

    with GROUND_TRUTH_FILE.open(
        "r",
        encoding="utf-8"
    ) as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                item = json.loads(line)

            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at line {line_number}"
                ) from error

            # Support both the legacy schema and the current RAGAS JSONL schema.
            question = item.get("question") or item.get("user_input")
            reference = item.get("reference")

            if not question:
                raise ValueError(
                    f"Missing 'question' or 'user_input' at line {line_number}"
                )

            if not reference:
                raise ValueError(
                    f"Missing 'reference' at line {line_number}"
                )

            # Current dataset uses tender_id/company_id; older files may use relevant_source.
            has_source_ids = bool(item.get("relevant_source")) or bool(
                item.get("tender_id") or item.get("company_id")
            )

            if not has_source_ids:
                raise ValueError(
                    f"Missing 'relevant_source' or tender_id/company_id at line {line_number}"
                )

            # Normalize into the keys used by the rest of this evaluation script.
            item["question"] = question

            if not item.get("relevant_source"):
                item["relevant_source"] = [
                    source_id
                    for source_id in (
                        item.get("tender_id"),
                        item.get("company_id")
                    )
                    if source_id
                ]

            dataset.append(item)

    if not dataset:
        raise ValueError("Ground truth dataset is empty.")

    return dataset


# ============================================================
# 5. NORMALIZE SOURCE IDS
# ============================================================

def normalize_sources(raw_sources):

    if isinstance(raw_sources, str):

        sources = raw_sources.split("+")

    elif isinstance(raw_sources, list):

        sources = raw_sources

    else:

        raise TypeError(
            "relevant_source must be a string or list."
        )

    # Remove empty values and duplicate source IDs
    sources = list(dict.fromkeys(
        source.strip()
        for source in sources
        if str(source).strip()
    ))

    if not sources:
        raise ValueError("No relevant source IDs found.")

    return sources


# ============================================================
# 6. RETRIEVE DOCUMENTS FROM QDRANT
# ============================================================

def retrieve_documents(question, source_ids):

    tender_query, company_query = split_tender_company_query(question)
    groups = []

    for source_id in source_ids:

        print(
            f"Retrieving from source: {source_id}",
            flush=True
        )

        if source_id.startswith("TND"):

            documents = retrieve_tender_documents(
                query=tender_query,
                tender_id=source_id,
                top_k=CANDIDATE_K
            )

        elif source_id.startswith("COMP"):

            documents = retrieve_company_documents(
                query=company_query,
                company_id=source_id,
                top_k=CANDIDATE_K
            )

        else:

            raise ValueError(
                f"Unknown source ID: {source_id}"
            )

        groups.append(documents or [])

    all_documents = interleave_documents(groups)

    if not all_documents:

        raise ValueError(
            f"No documents retrieved for question: {question}"
        )

    # Remove exact duplicate chunks while preserving order
    unique_documents = []
    seen_chunks = set()

    for document in all_documents:

        metadata = document.metadata or {}

        key = (
            metadata.get("source"),
            metadata.get("tender_id"),
            metadata.get("company_id"),
            metadata.get("page"),
            document.page_content
        )

        if key not in seen_chunks:

            seen_chunks.add(key)
            unique_documents.append(document)

    return unique_documents


# ============================================================
# 7. GENERATE ANSWER USING BIDSAARTHI RAG PIPELINE
# ============================================================

def generate_rag_response(question, source_ids):

    # A. Retrieve relevant documents
    retrieved_docs = retrieve_documents(
        question,
        source_ids
    )

    # B. Rerank a wider page-deduped pool, then drop weak pages
    # and expand each hit to the surrounding page text.
    ranked_docs = rerank_documents(
        question,
        retrieved_docs,
        top_n=8
    )

    reranked_docs = prepare_answer_documents(
        retrieved_docs,
        ranked_docs
    )

    if not reranked_docs:

        raise ValueError(
            f"No documents available after reranking: {question}"
        )

    # C. Construct context using existing project function
    context = build_context(reranked_docs)

    # D. Generate answer using existing RAG chain
    answer = rag_chain.invoke({
        "context": context,
        "question": question
    })

    # E. Extract contexts for RAGAS
    retrieved_contexts = [
        document.page_content
        for document in reranked_docs
        if document.page_content.strip()
    ]

    return {
        "response": answer,
        "retrieved_contexts": retrieved_contexts,
        "retrieved_chunks": len(retrieved_docs),
        "reranked_chunks": len(reranked_docs)
    }


# ============================================================
# 8. CREATE RAGAS EVALUATION DATASET
# ============================================================

def create_evaluation_dataset(ground_truth):

    evaluation_samples = []

    for index, item in enumerate(
        ground_truth,
        start=1
    ):

        question = item["question"]

        reference = item["reference"]

        source_ids = normalize_sources(
            item["relevant_source"]
        )

        print("\n" + "=" * 65)

        print(
            f"QUESTION {index}/{len(ground_truth)}"
        )

        print(question)

        # Run BidSaarthi
        rag_output = generate_rag_response(
            question,
            source_ids
        )

        response = rag_output["response"]

        contexts = rag_output["retrieved_contexts"]

        # RAGAS sample
        sample = {

            "user_input": question,

            "retrieved_contexts": contexts,

            "response": response,

            "reference": reference

        }

        evaluation_samples.append(sample)

        print("\nGENERATED ANSWER:")
        print(response)

        print(
            f"\nRetrieved chunks: {rag_output['retrieved_chunks']}"
        )

        print(
            f"Reranked chunks: {rag_output['reranked_chunks']}"
        )

    return evaluation_samples


# ============================================================
# 9. INITIALIZE EVALUATOR MODELS
# ============================================================

def initialize_evaluator():

    # Reuse existing Groq LLM
    evaluator_llm = LangchainLLMWrapper(
        llm
    )

    # Reuse existing HuggingFace embeddings
    evaluator_embeddings = LangchainEmbeddingsWrapper(
        embeddings
    )

    return evaluator_llm, evaluator_embeddings


# ============================================================
# 10. INITIALIZE RAGAS METRICS
# ============================================================

def initialize_metrics(
    evaluator_llm,
    evaluator_embeddings
):

    metrics = [

        Faithfulness(
            llm=evaluator_llm
        ),

        ResponseRelevancy(
            llm=evaluator_llm,
            embeddings=evaluator_embeddings,
            strictness=1
        ),

        LLMContextPrecisionWithReference(
            llm=evaluator_llm
        ),

        LLMContextRecall(
            llm=evaluator_llm
        ),

        AnswerCorrectness(
            llm=evaluator_llm,
            embeddings=evaluator_embeddings
        ),

        NoiseSensitivity(
            llm=evaluator_llm
        )

    ]

    return metrics


# ============================================================
# 11. SAVE EVALUATION DATASET
# ============================================================

def save_evaluation_dataset(samples):

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        RESULTS_DIR / "ragas_dataset.jsonl"
    )

    with output_file.open(
        "w",
        encoding="utf-8"
    ) as file:

        for sample in samples:

            file.write(
                json.dumps(
                    sample,
                    ensure_ascii=False
                ) + "\n"
            )

    print(
        f"\nEvaluation dataset saved: {output_file}"
    )


# ============================================================
# 12. SAVE RAGAS RESULTS
# ============================================================

def _metric_column(dataframe, metric):

    if metric in dataframe.columns:
        return metric

    if metric == "noise_sensitivity":
        for name in dataframe.columns:
            if str(name).startswith("noise_sensitivity"):
                return name

    return None


def save_results(dataframe):

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save detailed results
    csv_file = (
        RESULTS_DIR / "ragas_results.csv"
    )

    dataframe.to_csv(
        csv_file,
        index=False,
        encoding="utf-8-sig"
    )

    # Save JSON results
    json_file = (
        RESULTS_DIR / "ragas_results.json"
    )

    with json_file.open(
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            dataframe.to_json(
                orient="records",
                indent=4,
                force_ascii=False
            )
        )

    # Calculate average scores
    metric_names = [

        "faithfulness",

        "answer_relevancy",

        "llm_context_precision_with_reference",

        "context_recall",

        "answer_correctness",

        "noise_sensitivity"

    ]

    summary = {}
    questions_scored = {}

    for metric in metric_names:

        column = _metric_column(dataframe, metric)

        if column is None:
            continue

        scores = dataframe[column].dropna()
        questions_scored[metric] = int(scores.shape[0])

        summary[metric] = (
            round(float(scores.mean()), 4)
            if not scores.empty
            else None
        )

    summary["questions_scored"] = questions_scored
    summary["questions_total"] = int(len(dataframe))

    summary_file = (
        RESULTS_DIR / "ragas_summary.json"
    )

    with summary_file.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    return summary


# ============================================================
# 13. MAIN EVALUATION
# ============================================================

def main():

    print("\n========== BIDSAARTHI RAGAS EVALUATION ==========\n")

    # Step 1: Load ground truth
    ground_truth = load_ground_truth()

    print(
        f"Loaded {len(ground_truth)} evaluation questions."
    )

    # Step 2: Generate RAG responses and contexts
    evaluation_samples = create_evaluation_dataset(
        ground_truth
    )

    # Step 3: Save generated evaluation dataset
    save_evaluation_dataset(
        evaluation_samples
    )

    # Step 4: Initialize evaluator models

    evaluator_llm, evaluator_embeddings = (
        initialize_evaluator()
    )

    # Step 6: Initialize metrics
    metrics = initialize_metrics(
        evaluator_llm,
        evaluator_embeddings
    )

    print("\nStarting RAGAS metric evaluation...\n")

    # Step 7: Score one question at a time so a failed judge
    # call does not discard the rest of the dataset.
    frames = []
    run_config = RunConfig(
        max_workers=1,
        timeout=180,
        max_retries=3
    )

    for index, sample in enumerate(evaluation_samples, start=1):
        print(
            f"\nScoring question {index}/{len(evaluation_samples)}",
            flush=True
        )

        try:
            result = evaluate(
                dataset=EvaluationDataset.from_list([sample]),
                metrics=metrics,
                run_config=run_config
            )
            frames.append(result.to_pandas())

        except Exception as error:
            print(
                f"Scoring failed for question {index}: {error}",
                flush=True
            )
            failed = dict(sample)
            failed["evaluation_error"] = str(error)
            frames.append(pd.DataFrame([failed]))

    if not frames:
        raise RuntimeError("RAGAS produced no results.")

    results_frame = pd.concat(frames, ignore_index=True)

    # Step 8: Save results
    summary = save_results(results_frame)

    # Step 9: Display summary
    print("\n========== RAGAS EVALUATION RESULTS ==========\n")

    for metric, score in summary.items():

        print(
            f"{metric}: "
            f"{score if score is not None else 'N/A'}"
        )

    print("\n==============================================")

    print(
        f"Completed questions: {len(evaluation_samples)}"
    )

    print(
        f"Results directory: {RESULTS_DIR.resolve()}"
    )

    print("\nEvaluation completed successfully.")


# ============================================================
# 14. EXECUTION
# ============================================================

if __name__ == "__main__":

    main()