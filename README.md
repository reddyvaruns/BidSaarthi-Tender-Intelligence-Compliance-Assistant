
# BidSaarthi

AI-Powered Government Tender Intelligence Platform.

## Features

- PDF document ingestion
- Multiple PDF uploads per Tender ID or Company ID
- Document parsing and chunking
- Dense embeddings
- Sparse BM25 embeddings
- Qdrant hybrid retrieval
- Reciprocal Rank Fusion
- Top-K retrieval
- Cross-encoder reranking
- Groq GPT-OSS answer generation
- Source-aware question answering
- FastAPI REST endpoints

## Architecture

PDF -> Parsing -> Chunking -> Embeddings
-> Qdrant Hybrid Retrieval -> Reranking
-> LLM -> Answer with Sources

## Setup

1. Create virtual environment.

2. Install dependencies.

pip install -r requirements.txt

3. Configure .env.

4. Start FastAPI.

uvicorn app.main:app --reload

5. Open Swagger UI.

http://127.0.0.1:8000/docs
