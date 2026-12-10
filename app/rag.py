import hashlib
from pathlib import Path
import os
import re
from uuid import uuid4

import time

from langchain_core.documents import Document

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import (
    QdrantVectorStore,
    RetrievalMode,
    FastEmbedSparse
)

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from qdrant_client import QdrantClient

from sentence_transformers import CrossEncoder

from app.config import (
    GROQ_API_KEY,
    GROQ_MODEL,
    QDRANT_URL,
    QDRANT_API_KEY,
    QDRANT_COLLECTION,
    EMBEDDING_MODEL,
    RERANKER_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    RETRIEVAL_TOP_K,
    RERANK_TOP_N,
    RERANK_SCORE_FLOOR,
    COMPANY_COLLECTION,
    LLM_MAX_TOKENS,
    LLM_REASONING_EFFORT
)

from qdrant_client.models import (
    Filter,
    FieldCondition,
    MatchValue,
    PayloadSchemaType
)


# ==========================================
# 1. INITIALIZE MODELS
# ==========================================

embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

sparse_embeddings = FastEmbedSparse(
    model_name="Qdrant/bm25"
)

llm = ChatGroq(
    model=GROQ_MODEL,
    groq_api_key=GROQ_API_KEY,
    temperature=0,
    max_tokens=LLM_MAX_TOKENS,
    # gpt-oss reasoning models: keep thinking short so the answer
    # (the JSON) is not starved of tokens
    reasoning_effort=LLM_REASONING_EFFORT
)

reranker = CrossEncoder(
    RERANKER_MODEL,
    device="cpu"
)


# ==========================================
# 2. QDRANT CONNECTION
# ==========================================

client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY
)


def get_vector_store(collection_name=QDRANT_COLLECTION):

    if client.collection_exists(collection_name):

        vector_store = QdrantVectorStore.from_existing_collection(
            embedding=embeddings,
            sparse_embedding=sparse_embeddings,
            collection_name=collection_name,
            url=QDRANT_URL,
            api_key=QDRANT_API_KEY,
            retrieval_mode=RetrievalMode.HYBRID,
        )

    else:
        vector_store = None

    return vector_store


# ==========================================
# 3. PDF INGESTION
# ==========================================

def load_pdf(file_path, filename):

    loader = PyPDFLoader(file_path)

    documents = loader.load()

    for document in documents:

        document.metadata["source"] = filename

        document.metadata["document_type"] = "government_tender"

    return documents


# ==========================================
# 4. DOCUMENT CHUNKING
# ==========================================

def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ],
        add_start_index=True
    )

    chunks = splitter.split_documents(documents)

    return chunks


# ==========================================
# 5. DOCUMENT VECTOR STORAGE
# ==========================================

def index_documents(chunks, collection_name=QDRANT_COLLECTION):

    if not chunks:
        raise ValueError("No document chunks available")

    vector_store = get_vector_store(collection_name)

    ids = [str(uuid4()) for _ in chunks]

    if vector_store is None:

        vector_store = QdrantVectorStore.from_documents(
            documents=chunks,
            embedding=embeddings,
            sparse_embedding=sparse_embeddings,
            collection_name=collection_name,
            url=QDRANT_URL,
            api_key=QDRANT_API_KEY,
            retrieval_mode=RetrievalMode.HYBRID,
            ids=ids
        )

    else:

        vector_store.add_documents(
            documents=chunks,
            ids=ids
        )

    return len(chunks)



# ==========================================
# DOCUMENT FINGERPRINT
# ==========================================

def calculate_file_hash(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            sha256.update(chunk)

    return sha256.hexdigest()



# ==========================================
# DUPLICATE DOCUMENT DETECTION
# ==========================================


def is_duplicate_document(
    collection_name,
    document_hash,
    company_id=None,
    tender_id=None
):

    if not client.collection_exists(collection_name):
        return False

    # Create required Qdrant payload indexes
    fields = ["metadata.document_hash"]

    if company_id:
        fields.append("metadata.company_id")

    if tender_id:
        fields.append("metadata.tender_id")

    for field in fields:

        client.create_payload_index(
            collection_name=collection_name,
            field_name=field,
            field_schema=PayloadSchemaType.KEYWORD,
            wait=True
        )

    # Build duplicate detection filter
    conditions = [
        FieldCondition(
            key="metadata.document_hash",
            match=MatchValue(value=document_hash)
        )
    ]

    if company_id:
        conditions.append(
            FieldCondition(
                key="metadata.company_id",
                match=MatchValue(value=company_id)
            )
        )

    if tender_id:
        conditions.append(
            FieldCondition(
                key="metadata.tender_id",
                match=MatchValue(value=tender_id)
            )
        )

    result = client.count(
        collection_name=collection_name,
        count_filter=Filter(must=conditions),
        exact=True
    )

    return result.count > 0



# ==========================================
# 6. COMPLETE INGESTION PIPELINE
# ==========================================



# ==========================================
# PDF INGESTION WITH DUPLICATE PREVENTION
# ==========================================

def ingest_pdf(
    file_path,
    filename,
    collection_name=QDRANT_COLLECTION,
    company_id=None,
    tender_id=None
):

    # 1. Calculate SHA-256 fingerprint
    document_hash = calculate_file_hash(file_path)

    # 2. Check for existing document
    if is_duplicate_document(
        collection_name=collection_name,
        document_hash=document_hash,
        company_id=company_id,
        tender_id=tender_id
    ):

        return {
            "filename": filename,
            "status": "duplicate",
            "message": "This document is already indexed.",
            "document_hash": document_hash
        }

    # 3. Load PDF
    documents = load_pdf(file_path, filename)

    # 4. Attach metadata. page_text is the parent page, copied onto
    # each chunk so a retrieved fragment can be expanded later.
    for document in documents:

        document.metadata["page_text"] = document.page_content

        if company_id:
            document.metadata["company_id"] = company_id

        if tender_id:
            document.metadata["tender_id"] = tender_id

        document.metadata["document_hash"] = document_hash

        document.metadata["document_type"] = (
            "company" if company_id
            else "government_tender"
        )

    # 5. Split into chunks
    chunks = split_documents(documents)

    # 6. Index chunks
    total_chunks = index_documents(
        chunks,
        collection_name
    )

    return {
        "filename": filename,
        "total_pages": len(documents),
        "total_chunks": total_chunks,
        "document_type": (
            "company" if company_id
            else "government_tender"
        ),
        "company_id": company_id,
        "tender_id": tender_id,
        "document_hash": document_hash,
        "status": "indexed"
    }



# ==========================================
# QUERY SPLIT AND RESULT MERGING
# ==========================================

_COMPANY_CONTINUATION = re.compile(
    r"^(?:,)?\s+(?:and|together with)\s+"
    r"(?:what|who|retrieve|compare|calculate|mention|identify|the company)\b",
    re.IGNORECASE,
)


def split_tender_company_query(question):
    """
    Split a question that asks for both a tender fact and a company
    fact. Each collection is then searched with its own half.
    Questions that only concern one side are returned unchanged.
    """
    text = " ".join(str(question).split())

    mentions_company = re.search(r"\bcompany\b", text, re.IGNORECASE)
    mentions_tender = re.search(
        r"\b(tender|clause|appendix|nit)\b",
        text,
        re.IGNORECASE,
    )

    if not mentions_company or not mentions_tender:
        return text, text

    for match in re.finditer(
        r"(?:,)?\s+(?:and|together with)\s+",
        text,
        re.IGNORECASE,
    ):
        if not _COMPANY_CONTINUATION.match(text[match.start():]):
            continue

        tender_part = text[:match.start()].strip(" ,.;")
        company_part = text[match.end():].strip()

        if tender_part and company_part:
            return tender_part, company_part

    return text, text


def interleave_documents(document_groups):
    """Round-robin merge so one collection cannot fill the top ranks."""
    buckets = [list(group or []) for group in document_groups]
    merged = []

    while any(buckets):
        for bucket in buckets:
            if bucket:
                merged.append(bucket.pop(0))

    return merged


def page_identity(document):
    metadata = document.metadata or {}
    source_id = (
        metadata.get("tender_id")
        or metadata.get("company_id")
        or metadata.get("source")
    )
    page = metadata.get("page")

    if source_id is None or page is None:
        return ("chunk", id(document))

    return (str(source_id), str(page))


def display_page(metadata):
    """PyPDFLoader stores page as a zero-based index."""
    page = (metadata or {}).get("page", "Unknown")

    if isinstance(page, bool):
        return page

    if isinstance(page, int):
        return page + 1

    if isinstance(page, str) and page.strip().isdigit():
        return int(page.strip()) + 1

    return page


def expand_selected_to_pages(selected, candidates):
    """
    Replace each selected chunk with the full page when it was stored
    at ingest, otherwise with the retrieved chunks from that page.
    """
    grouped = {}

    for document in candidates or []:
        grouped.setdefault(page_identity(document), []).append(document)

    expanded = []
    seen = set()

    for document in selected or []:
        key = page_identity(document)

        if key in seen:
            continue

        seen.add(key)
        metadata = dict(document.metadata or {})
        page_text = metadata.get("page_text")

        if page_text:
            content = page_text
        else:
            parts = grouped.get(key, [document])
            parts = sorted(
                parts,
                key=lambda item: (item.metadata or {}).get("start_index") or 0,
            )
            contents = []
            seen_text = set()

            for part in parts:
                text = part.page_content
                if not text or text in seen_text:
                    continue
                seen_text.add(text)
                contents.append(text)

            content = "\n".join(contents)

        metadata.pop("page_text", None)
        expanded.append(
            Document(page_content=content, metadata=metadata)
        )

    return expanded


def filter_by_rerank_score(documents, floor=None, minimum=2):
    """Drop chunks the reranker scores below the floor. Keep at least `minimum`."""
    if not documents:
        return []

    cutoff = RERANK_SCORE_FLOOR if floor is None else floor
    kept = [
        document for document in documents
        if float((document.metadata or {}).get("rerank_score", 0)) >= cutoff
    ]

    if len(kept) < min(minimum, len(documents)):
        return list(documents[:minimum])

    return kept


def prepare_answer_documents(retrieved_docs, reranked_docs, minimum=2):
    kept = filter_by_rerank_score(reranked_docs, minimum=minimum)
    return expand_selected_to_pages(kept, retrieved_docs)


# ==========================================
# 7. HYBRID RETRIEVAL
# ==========================================

def hybrid_retrieval(query):

    vector_store = get_vector_store()

    if vector_store is None:
        raise ValueError("No tender documents indexed yet")

    retrieved_docs = vector_store.similarity_search(
        query=query,
        k=RETRIEVAL_TOP_K
    )

    return retrieved_docs




# ==========================================
# TENDER-SPECIFIC HYBRID RETRIEVAL
# ==========================================

def retrieve_tender_documents(
    query,
    tender_id,
    top_k=15
):

    if not tender_id or not tender_id.strip():
        raise ValueError("Tender ID is required")

    vector_store = get_vector_store(QDRANT_COLLECTION)

    if vector_store is None:
        raise ValueError("No tender documents indexed")

    tender_filter = Filter(
        must=[
            FieldCondition(
                key="metadata.tender_id",
                match=MatchValue(
                    value=tender_id.strip()
                )
            )
        ]
    )

    retrieved_docs = vector_store.similarity_search(
        query=query,
        k=top_k,
        filter=tender_filter
    )

    return retrieved_docs



# ==========================================
# COMPANY-SPECIFIC HYBRID RETRIEVAL
# ==========================================

def retrieve_company_documents(
    query,
    company_id,
    top_k=15
):

    if not company_id or not company_id.strip():
        raise ValueError("Company ID is required")

    vector_store = get_vector_store(COMPANY_COLLECTION)

    if vector_store is None:
        raise ValueError("No company documents indexed yet")

    # Restrict retrieval to the requested company
    company_filter = Filter(
        must=[
            FieldCondition(
                key="metadata.company_id",
                match=MatchValue(value=company_id.strip())
            )
        ]
    )

    # Dense + Sparse hybrid retrieval
    retrieved_docs = vector_store.similarity_search(
        query=query,
        k=top_k,
        filter=company_filter
    )

    return retrieved_docs


# ==========================================
# 8. CROSS ENCODER RERANKING
# ==========================================

def rerank_documents(query, documents, top_n=None):

    if not documents:
        return []

    pairs = [
        [query, document.page_content]
        for document in documents
    ]

    scores = reranker.predict(
        pairs,
        batch_size=16,
        show_progress_bar=False
    )

    ranked_results = sorted(
        zip(documents, scores),
        key=lambda item: float(item[1]),
        reverse=True
    )

    limit = top_n or RERANK_TOP_N
    reranked_docs = []
    seen_pages = set()

    for document, score in ranked_results:
        key = page_identity(document)

        if key in seen_pages:
            continue

        seen_pages.add(key)
        document.metadata["rerank_score"] = float(score)
        reranked_docs.append(document)

        if len(reranked_docs) >= limit:
            break

    return reranked_docs


# ==========================================
# 9. CONTEXT CONSTRUCTION
# ==========================================

def build_context(documents):

    context_parts = []

    for index, document in enumerate(documents, start=1):

        source = document.metadata.get("source", "Unknown")

        page = display_page(document.metadata)

        content = f"""
        [Source {index}]
        Document: {source}
        Page: {page}

        Content:
        {document.page_content}
        """

        context_parts.append(content)

    return "\n\n".join(context_parts)


# ==========================================
# 10. LLM PROMPT
# ==========================================

prompt = ChatPromptTemplate.from_messages([

    (
        "system",
        """
        You are BidSaarthi, an AI-powered government
        tender intelligence assistant.

        Your responsibility is to analyze government
        tender documents accurately.

        RULES:

        1. Answer using only the provided context.
        2. Never invent tender requirements.
        3. If information is unavailable, clearly say so.
        4. Distinguish mandatory and optional requirements.
        5. Preserve financial amounts, percentages,
           dates and technical specifications accurately.
        6. Mention source document and page number
           wherever possible.
        7. Clearly identify missing information.
        8. Do not assume that a company is eligible
           without sufficient evidence.

        CONTEXT:

        {context}
        """
    ),

    (
        "human",
        "{question}"
    )

])


# ==========================================
# 11. RAG GENERATION CHAIN
# ==========================================

rag_chain = prompt | llm | StrOutputParser()


# ==========================================
# 12. COMPLETE RAG PIPELINE
# ==========================================

def ask_question(query):

    # Step 1: Hybrid retrieval
    retrieved_docs = hybrid_retrieval(query)

    # Step 2: Cross-encoder reranking, then keep pages the reranker trusts
    ranked_docs = rerank_documents(
        query,
        retrieved_docs
    )
    reranked_docs = prepare_answer_documents(
        retrieved_docs,
        ranked_docs
    )

    # Step 3: Context construction
    context = build_context(reranked_docs)

    # Step 4: LLM generation
    answer = rag_chain.invoke({
        "context": context,
        "question": query
    })

    # Step 5: Source information
    sources = []

    for document in reranked_docs:

        sources.append({
            "filename": document.metadata.get(
                "source", "Unknown"
            ),
            "page": display_page(document.metadata),
            "rerank_score": document.metadata.get(
                "rerank_score"
            ),
            "content": document.page_content[:500]
        })

    return {
        "question": query,
        "answer": answer,
        "retrieved_chunks": len(retrieved_docs),
        "reranked_chunks": len(reranked_docs),
        "sources": sources
    }





# ==========================================
# COMPANY DOCUMENT QUESTION ANSWERING
# ==========================================

def ask_company_question(query, company_id):

    start = time.perf_counter()

    # 1. Retrieval
    retrieved_docs = retrieve_company_documents(
        query=query,
        company_id=company_id,
        top_k=RETRIEVAL_TOP_K
    )

    print(
        f"Company retrieval: {time.perf_counter() - start:.2f}s",
        flush=True
    )

    if not retrieved_docs:
        raise ValueError(
            f"No relevant documents found for company {company_id}"
        )

    # 2. Reranking
    step = time.perf_counter()

    ranked_docs = rerank_documents(query, retrieved_docs)
    reranked_docs = prepare_answer_documents(
        retrieved_docs,
        ranked_docs
    )

    print(
        f"Company reranking: {time.perf_counter() - step:.2f}s",
        flush=True
    )

    # 3. Context
    context = build_context(reranked_docs)

    # 4. LLM
    step = time.perf_counter()

    answer = rag_chain.invoke({
        "context": context,
        "question": query
    })

    print(
        f"Company LLM: {time.perf_counter() - step:.2f}s",
        flush=True
    )

    # 5. Sources
    sources = [
        {
            "filename": doc.metadata.get("source", "Unknown"),
            "page": display_page(doc.metadata),
            "company_id": doc.metadata.get("company_id"),
            "rerank_score": doc.metadata.get("rerank_score"),
            "content": doc.page_content[:500]
        }
        for doc in reranked_docs
    ]

    return {
        "company_id": company_id,
        "question": query,
        "answer": answer,
        "retrieved_chunks": len(retrieved_docs),
        "reranked_chunks": len(reranked_docs),
        "sources": sources
    }
