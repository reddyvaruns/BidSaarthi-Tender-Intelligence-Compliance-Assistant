import traceback
import os
import tempfile

from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.rag import ingest_pdf, ask_question, ask_company_question
from app.config import COMPANY_COLLECTION, QDRANT_COLLECTION

from app.eligibility import assess_eligibility


# ==========================================
# 1. FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="BidSaarthi API",
    description="Hybrid RAG Tender Intelligence Platform",
    version="1.0.0"
)


# ==========================================
# 2. CORS CONFIGURATION
# ==========================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


# ==========================================
# 3. REQUEST SCHEMA
# ==========================================

class QuestionRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=2000
    )



class CompanyQuestionRequest(BaseModel):

    company_id: str = Field(
        min_length=1,
        max_length=100
    )

    question: str = Field(
        min_length=1,
        max_length=2000
    )
# ==========================================
# 4. ROOT ENDPOINT
# ==========================================

@app.get("/")
def home():

    return {
        "application": "BidSaarthi",
        "description": "AI Tender Intelligence Platform",
        "status": "running"
    }


# ==========================================
# 5. HEALTH ENDPOINT
# ==========================================

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "application": "BidSaarthi",
        "llm": "Groq GPT-OSS",
        "vector_database": "Qdrant",
        "retrieval": "Hybrid RAG"
    }


# ==========================================
# 6. PDF INGESTION ENDPOINT
# ==========================================

@app.post("/ingest")
async def upload_tender(
    tender_id: str = Form(...),
    file: UploadFile = File(...)
):

    if not file.filename.lower().endswith(".pdf"):

        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported"
        )

    temp_path = None

    try:

        content = await file.read()

        if not content:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty"
            )

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as temp_file:

            temp_file.write(content)

            temp_path = temp_file.name

        result = ingest_pdf(
            file_path=temp_path,
            filename=file.filename,
            collection_name=QDRANT_COLLECTION,
            tender_id=tender_id.strip()
        )

        return result

    except HTTPException:
        raise

    except Exception as error:

        print("\n========== TENDER INGESTION ERROR ==========")
        traceback.print_exc()
        print("============================================\n")

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )

    finally:

        if temp_path and os.path.exists(temp_path):

            os.remove(temp_path)




# ==========================================
# COMPANY DOCUMENT INGESTION
# ==========================================

@app.post("/ingest/company")
async def upload_company_document(
    company_id: str = Form(...),
    file: UploadFile = File(...)
):

    # Validate company ID
    company_id = company_id.strip()

    if not company_id:
        raise HTTPException(
            status_code=400,
            detail="Company ID is required"
        )

    # Validate file
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported"
        )

    content = await file.read()

    if not content:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty"
        )

    temp_path = None

    try:

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as temp_file:

            temp_file.write(content)
            temp_path = temp_file.name

        # Ingest into company collection
        result = ingest_pdf(
            file_path=temp_path,
            filename=file.filename,
            collection_name=COMPANY_COLLECTION,
            company_id=company_id
        )

        return {
            "message": "Company document indexed successfully",
            "company_id": company_id,
            "collection": COMPANY_COLLECTION,
            **result
        }

    except Exception as error:

        print("\n========== COMPANY INGESTION ERROR ==========")
        traceback.print_exc()
        print("=============================================\n")

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )

    finally:

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)



# ==========================================
# 7. QUESTION ANSWERING ENDPOINT
# ==========================================

@app.post("/chat")
def chat(request: QuestionRequest):

    try:

        result = ask_question(
            request.question
        )

        return result

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )




# ==========================================
# COMPANY DOCUMENT QUESTION ANSWERING
# ==========================================

@app.post("/company/chat")
def company_chat(request: CompanyQuestionRequest):

    try:

        result = ask_company_question(
            query=request.question,
            company_id=request.company_id.strip()
        )

        return result

    except ValueError as error:

        raise HTTPException(
            status_code=404,
            detail=str(error)
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )



class EligibilityRequest(BaseModel):

    company_id: str = Field(
        min_length=1,
        max_length=100
    )

    tender_id: str = Field(
        min_length=1,
        max_length=100
    )

    tender_query: str = Field(
        default="",
        max_length=2000
    )



# ==========================================
# TENDER ELIGIBILITY ASSESSMENT
# ==========================================

@app.post("/eligibility/assess")
def eligibility_assessment(
    request: EligibilityRequest
):

    try:

        result = assess_eligibility(
            company_id=request.company_id.strip(),
            tender_id=request.tender_id.strip(),
            tender_query=request.tender_query or None
        )

        return result

    except ValueError as error:

        raise HTTPException(
            status_code=404,
            detail=str(error)
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
