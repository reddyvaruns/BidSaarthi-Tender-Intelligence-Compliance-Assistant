# BidSaarthi

BidSaarthi is a tender intelligence application for indexing government tender PDFs and company documents, asking source-grounded questions, and preparing an AI-assisted eligibility assessment.

## What it does

- Ingests multiple PDFs under a tender ID or company ID. It extracts page text, splits it into overlapping chunks, fingerprints each PDF with SHA-256 to prevent duplicate indexing within that ID, and stores the chunks in Qdrant.
- Maintains separate Qdrant collections for tender documents and company documents.
- Retrieves documents using dense and BM25 sparse search, reranks candidates with a Hugging Face cross-encoder, and asks a Groq-hosted model to answer from retrieved context with source pages.
- Compares requirements extracted from a tender with facts extracted from the selected company's documents. The assessment includes evidence, certificate expiry checks, conflicting evidence checks, and statuses of `Qualified`, `Not Qualified`, or `Insufficient Evidence`.
- Provides a Streamlit interface for PDF upload, tender/company question answering, and eligibility assessment. The interface can download the assessment as JSON or PDF.
- Includes retrieval and answer-quality evaluation scripts.

Eligibility results are preliminary, AI-assisted document analysis. They are not independent verification or a legal determination; review the source documents and tender conditions before acting on a result.

## How the application works

```text
Tender PDF ──┐                         ┌─ Tender Qdrant collection
             ├─ PDF text → chunks → embeddings + BM25 ─┤
Company PDF ──┘                         └─ Company Qdrant collection

Question → filtered hybrid retrieval → cross-encoder reranking
         → page context → Groq answer with source references

Eligibility request → tender requirement extraction
                    + company fact extraction
                    → evidence comparison and deterministic checks
                    → structured assessment → Streamlit JSON/PDF downloads
```

The API uses the `bidsaarthi_tenders` collection by default for tender documents and `bidsaarthi_companies` for company documents. Each indexed chunk carries its source filename, page, document hash, and tender or company ID metadata. Tender chat searches the tender collection, while company chat filters retrieval to the company ID entered in the sidebar. Eligibility assessment uses both the selected tender ID and company ID.

## Requirements

- Python 3.10 or later
- A Groq API key and an accessible Qdrant instance (URL and API key)
- Network access on first startup to download the configured Hugging Face embedding and reranker models, unless they are already cached

Dependencies are listed in [`requirements.txt`](requirements.txt). PyTorch and transformer model downloads can require substantial disk space and startup time.

## Setup

Run these commands from the project root. On Windows, use `py` in place of `python` if needed.

```bash
python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS/Linux
source .venv/bin/activate
```

Install dependencies and create your local configuration:

```bash
python -m pip install -r requirements.txt
```

Copy `.env_example` to `.env`, then edit `.env` and set valid values for at least `GROQ_API_KEY`, `QDRANT_URL`, and `QDRANT_API_KEY`. The example file contains placeholders and a sample Qdrant URL; replace these with your own credentials and endpoint. Keep `.env` private.

Start the API in one terminal:

```bash
uvicorn app.main:app --reload
```

The API will be available at `http://127.0.0.1:8000`. Interactive API documentation is at `http://127.0.0.1:8000/docs` and the health endpoint is `http://127.0.0.1:8000/health`.

In a second terminal with the same environment activated, start the UI:

```bash
streamlit run app/streamlit_app.py
```

The UI defaults to the API at `http://127.0.0.1:8000`. To use a different API host, set `BIDSAARTHI_API_URL` in `.env` before starting Streamlit.

## Using the application

1. Open the Streamlit URL printed in the terminal.
2. Upload tender PDFs with a tender ID and company PDFs with a company ID. Multiple PDFs can share an ID. Uploads are processed in temporary files and removed after indexing; the indexed text and metadata remain in Qdrant.
3. In **Search Documents**, select tender or company documents and ask a question. For company documents, enter the company ID in the sidebar. Review the answer's source pages.
4. In **Company Eligibility Assessment**, enter the company ID, tender ID, and any assessment instructions, then run the assessment. Review the requirement statuses, evidence, and manual-review indicators before downloading the JSON or PDF report.

Uploading the same PDF again for the same tender or company ID returns a duplicate status instead of indexing it again. The same PDF may be indexed under a different ID.

## API reference

All endpoints are served by FastAPI. The request bodies below are JSON except for PDF ingestion, which uses multipart form data.

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/` | Basic application status |
| `GET` | `/health` | Health response identifying the configured service types |
| `POST` | `/ingest` | Index a tender PDF; form fields: `tender_id`, `file` |
| `POST` | `/ingest/company` | Index a company PDF; form fields: `company_id`, `file` |
| `POST` | `/chat` | Ask across indexed tender documents; JSON: `{"question": "..."}` |
| `POST` | `/company/chat` | Ask about one company; JSON: `{"company_id": "...", "question": "..."}` |
| `POST` | `/eligibility/assess` | Assess one company against one tender; JSON: `{"company_id": "...", "tender_id": "...", "tender_query": "..."}` |

`question` is required and limited to 2,000 characters. Company and tender IDs are required for their corresponding routes. `tender_query` is optional; if omitted, the assessment uses a built-in query covering common financial, technical, experience, and registration criteria. See `/docs` for full schemas and interactive requests.

## Configuration

All settings are loaded from `.env` by `app/config.py`. Required credentials are `GROQ_API_KEY`, `QDRANT_URL`, and `QDRANT_API_KEY`.

| Variable | Default | Purpose |
| --- | --- | --- |
| `GROQ_MODEL` | `openai/gpt-oss-20b` in code | Groq model used to generate answers and structured extraction/assessment output |
| `QDRANT_COLLECTION` | `bidsaarthi_tenders` | Tender document collection |
| `COMPANY_COLLECTION` | `bidsaarthi_companies` | Company document collection |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Dense text embedding model |
| `RERANKER_MODEL` | `BAAI/bge-reranker-base` | Cross-encoder reranking model |
| `CHUNK_SIZE` | `500` | Maximum chunk size used by the recursive text splitter |
| `CHUNK_OVERLAP` | `100` | Overlap between adjacent chunks |
| `RETRIEVAL_TOP_K` | `15` | Candidate count for retrieval and eligibility evidence collection |
| `RERANK_TOP_N` | `5` | Maximum pages retained by the normal answer reranker |
| `RERANK_SCORE_FLOOR` | `0` | Minimum reranker score; the pipeline keeps at least two results when available |
| `LLM_MAX_TOKENS` | `8192` | Groq generation token limit |
| `LLM_REASONING_EFFORT` | `low` | Reasoning effort passed to the Groq chat model |
| `ASSESSMENT_BATCH_SIZE` | `5` | Number of tender requirements assessed in each LLM batch |
| `BIDSAARTHI_API_URL` | `http://127.0.0.1:8000` | API base URL used by the Streamlit UI |

The checked-in `.env_example` sets `GROQ_MODEL=openai/gpt-oss-120b`, which overrides the code default if copied unchanged. Choose a model available to your Groq account.

## Evaluation

Evaluation data files are JSON Lines (one JSON object per line) and are kept separately from generated results:

- `evaluation/ground_truth.jsonl` supplies retrieval questions, IDs, and relevant pages for retrieval metrics.
- `evaluation/ragas_ground_truth.jsonl` supplies answer questions, tender/company IDs, and reference answers for RAGAS scoring.

Both scripts query the configured Qdrant collections, so index the evaluation tender/company documents under the IDs used in those datasets before running them. Run from the project root:

```bash
python evaluation/evaluate_retrieval.py
python evaluation/evaluate_ragas.py
```

Retrieval evaluation reports page-level metrics for hybrid retrieval and reranked results (including precision, recall, reciprocal rank, and NDCG). RAGAS evaluation generates answers and scores them for faithfulness, relevancy, context precision/recall, correctness, and noise sensitivity. Outputs are written to `evaluation/results/` as JSON/JSONL and CSV files; these are generated artifacts and should not be committed.

## Project layout

```text
app/
  config.py             Environment configuration and validation
  main.py               FastAPI application and endpoints
  rag.py                PDF ingestion, Qdrant retrieval, reranking, QA
  eligibility.py        Requirement extraction and eligibility assessment
  report_generator.py   PDF report generation
  streamlit_app.py      Streamlit user interface

evaluation/
  evaluate_retrieval.py Retrieval metrics evaluation
  evaluate_ragas.py    RAGAS answer-quality evaluation
  ground_truth.jsonl   Retrieval evaluation cases
  ragas_ground_truth.jsonl
                       RAGAS questions and reference answers

clear_database.py       Interactive deletion of indexed Qdrant points
requirements.txt        Python dependencies
.env_example            Example environment settings
```

`clear_database.py` deletes all points from both configured Qdrant collections after an interactive confirmation. Use it only when you intend to clear the indexed tender and company data. The `debug_company_*.py` files are developer utilities for inspecting company chunks and retrieval results.
