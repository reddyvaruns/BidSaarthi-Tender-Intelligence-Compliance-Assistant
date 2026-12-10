
from datetime import datetime, date
from collections import defaultdict

import re
import json
import logging
import difflib
from decimal import Decimal

from typing import List, Literal
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

from app.rag import (
    llm,
    retrieve_tender_documents,
    retrieve_company_documents,
    rerank_documents,
    build_context,
    expand_selected_to_pages
)

from app.config import RETRIEVAL_TOP_K, ASSESSMENT_BATCH_SIZE

logger = logging.getLogger(__name__)


# ==========================================
# 1. STRUCTURED OUTPUT SCHEMAS
# ==========================================

class TenderRequirement(BaseModel):
    requirement: str
    category: str = "Other"
    required_value: str = "Not specified"
    mandatory: bool = False
    source: str = "Unknown"
    page: str = "Unknown"


class TenderExtraction(BaseModel):

    requirements: List[TenderRequirement]



class CompanyFact(BaseModel):

    field: str

    value: str

    source: str = "Unknown"

    page: str = "Unknown"

    reporting_period: str = "Unknown"

    expiry_date: str = "Unknown"



class CompanyExtraction(BaseModel):

    facts: List[CompanyFact]



class AssessmentItem(BaseModel):
    requirement: str
    category: str = "Other"
    required_value: str = "Not specified"
    company_evidence: str = "No evidence available"
    status: Literal[
        "Qualified",
        "Not Qualified",
        "Insufficient Evidence"
    ] = "Insufficient Evidence"
    explanation: str = "Insufficient evidence to assess this requirement."
    mandatory: bool = False
    tender_source: str = "Unknown"
    tender_page: str = "Unknown"
    company_source: str = "Unknown"
    company_page: str = "Unknown"



class EligibilityReport(BaseModel):

    assessments: List[AssessmentItem]


# ==========================================
# 2. STRUCTURED OUTPUT PARSERS
# ==========================================

tender_parser = PydanticOutputParser(
    pydantic_object=TenderExtraction
)

company_parser = PydanticOutputParser(
    pydantic_object=CompanyExtraction
)

assessment_parser = PydanticOutputParser(
    pydantic_object=EligibilityReport
)



# ==========================================
# DETERMINISTIC VALIDATION
# ==========================================

def extract_quantity(text, requirement_type):

    text = text.lower().replace(",", "")

    if requirement_type == "turnover":

        pattern = (
            r"(\d+(?:\.\d+)?)\s*"
            r"(crores?|cr|lakhs?|lacs?|million|billion)"
        )

        match = re.search(pattern, text)

        if not match:
            return None

        value = Decimal(match.group(1))
        unit = match.group(2)

        multipliers = {
            "crore": Decimal("10000000"),
            "crores": Decimal("10000000"),
            "cr": Decimal("10000000"),
            "lakh": Decimal("100000"),
            "lakhs": Decimal("100000"),
            "lac": Decimal("100000"),
            "lacs": Decimal("100000"),
            "million": Decimal("1000000"),
            "billion": Decimal("1000000000")
        }

        return value * multipliers[unit]

    if requirement_type == "experience":

        pattern = (
            r"(\d+(?:\.\d+)?)\s*"
            r"(?:years?|yrs?)"
        )

        match = re.search(pattern, text)

        if not match:
            return None

        return Decimal(match.group(1))

    return None



# ==========================================
# CERTIFICATE EXPIRY VALIDATION
# ==========================================

def parse_expiry_date(value):

    if not value or value.strip().lower() in [
        "unknown", "not available", "n/a"
    ]:
        return None

    try:

        return date.fromisoformat(value.strip())

    except ValueError:

        return None


def validate_certificates(company_facts):

    today = date.today()

    results = []

    certificate_keywords = [
        "certificate",
        "iso",
        "gst",
        "registration",
        "license",
        "licence"
    ]

    for fact in company_facts:

        field = fact.field.lower()

        if not any(
            keyword in field
            for keyword in certificate_keywords
        ):
            continue

        expiry = parse_expiry_date(
            fact.expiry_date
        )

        if expiry is None:

            status = "Insufficient Evidence"

            explanation = (
                "Certificate expiry date is unavailable "
                "or could not be verified."
            )

        elif expiry < today:

            status = "Not Qualified"

            explanation = (
                f"Certificate expired on {expiry.isoformat()}."
            )

        else:

            status = "Qualified"

            explanation = (
                f"Certificate is valid until {expiry.isoformat()}."
            )

        results.append({

            "certificate": fact.field,

            "value": fact.value,

            "status": status,

            "expiry_date": fact.expiry_date,

            "source": fact.source,

            "page": fact.page,

            "explanation": explanation

        })

    return results


# ==========================================
# CONFLICTING EVIDENCE DETECTION
# ==========================================

def detect_conflicting_evidence(company_facts):

    grouped_facts = defaultdict(list)

    financial_keywords = [
        "turnover",
        "revenue",
        "annual sales",
        "net worth"
    ]

    for fact in company_facts:

        field = fact.field.lower().strip()

        if not any(
            keyword in field
            for keyword in financial_keywords
        ):
            continue

        key = (
            field,
            fact.reporting_period.strip().lower()
        )

        grouped_facts[key].append(fact)

    conflicts = []

    for (field, period), facts in grouped_facts.items():

        unique_values = {
            fact.value.strip().lower()
            for fact in facts
        }

        if len(unique_values) > 1:

            conflicts.append({

                "field": field,

                "reporting_period": period,

                "conflicting_values": [
                    {
                        "value": fact.value,
                        "source": fact.source,
                        "page": fact.page
                    }
                    for fact in facts
                ],

                "status": "Conflict Detected",

                "explanation": (
                    "Multiple different values were found "
                    "for the same financial field and "
                    "reporting period. Manual verification "
                    "is required."
                )

            })

    return conflicts



def deterministic_validation(item):

    requirement_text = (
        f"{item.requirement} {item.required_value}"
    ).lower()

    evidence_text = item.company_evidence.lower()

    # --------------------------------------
    # TURNOVER VALIDATION
    # --------------------------------------

    if any(word in requirement_text for word in [
        "turnover",
        "annual revenue",
        "annual sales"
    ]):

        required = extract_quantity(
            requirement_text,
            "turnover"
        )

        actual = extract_quantity(
            evidence_text,
            "turnover"
        )

        if required is not None and actual is not None:

            if actual >= required:

                item.status = "Qualified"

                item.explanation = (
                    "Deterministic turnover validation: "
                    "company turnover meets or exceeds "
                    "the tender requirement."
                )

            else:

                item.status = "Not Qualified"

                item.explanation = (
                    "Deterministic turnover validation: "
                    "company turnover is below the "
                    "required threshold."
                )

    # --------------------------------------
    # EXPERIENCE VALIDATION
    # --------------------------------------

    elif "experience" in requirement_text:

        required = extract_quantity(
            requirement_text,
            "experience"
        )

        actual = extract_quantity(
            evidence_text,
            "experience"
        )

        if required is not None and actual is not None:

            if actual >= required:

                item.status = "Qualified"

                item.explanation = (
                    "Deterministic experience validation: "
                    "company experience meets the requirement."
                )

            else:

                item.status = "Not Qualified"

                item.explanation = (
                    "Deterministic experience validation: "
                    "company experience is below the requirement."
                )

    return item


# ==========================================
# 3. TENDER REQUIREMENT EXTRACTION
# ==========================================

tender_prompt = ChatPromptTemplate.from_template("""

You are a government tender document analyst.

Extract all eligibility-related requirements from
the supplied tender context.

Include:

- Minimum annual turnover
- Previous project experience
- Technical qualifications
- Mandatory certifications
- Financial eligibility
- Registration requirements
- Other mandatory conditions

Rules:

1. Extract only explicitly supported requirements.
2. Preserve exact amounts, dates and quantities.
3. Mark a requirement mandatory only when the tender explicitly makes it mandatory.
4. If mandatory status is unclear, use false and do not infer it.
5. Do not invent missing information.
5. Include source filename and page number.
6. Use "Unknown" if source metadata is unavailable.
7. Separate different requirements into individual items.
8. Every extracted fact must include its source filename.
9. Every extracted fact must include its original PDF page number.
10. Never assign a source that does not appear in the context.
11. If the source or page cannot be identified, use Unknown.
12. Always include category and required_value; use "Other" and "Not specified" if unclear.

Tender context:

{context}

{format_instructions}

""")


# ==========================================
# 4. COMPANY FACT EXTRACTION
# ==========================================

company_prompt = ChatPromptTemplate.from_template("""

You are a company document analyst.

Extract company information from the supplied context.

Look for:

- Annual turnover
- Financial information
- Years of experience
- Completed projects
- Technical capabilities
- Certifications
- Registration details
- Other relevant qualifications

Rules:

1. Extract only facts supported by documents.
2. Preserve amounts, dates and units.
3. Do not assume missing information.
4. Do not treat an expired certificate as valid.
5. Include source filename and page number.
6. Keep conflicting values as separate facts.
7. Use "Unknown" when metadata is unavailable.
8. Every extracted fact must include its source filename.
9. Every extracted fact must include its original PDF page number.
10. Never assign a source that does not appear in the context.
11. If the source or page cannot be identified, use Unknown.


Company context:

{context}

ADDITIONAL EXTRACTION RULES:

1. Extract certificate issue dates where available.
2. Extract certificate expiry dates where available.
3. Return expiry dates in YYYY-MM-DD format.
4. If expiry date is unavailable, return Unknown.
5. Extract financial reporting periods.
6. Distinguish FY 2023-24 from FY 2024-25.
7. Do not combine different financial years.
8. Extract every distinct turnover value.
9. Preserve the original financial amount and currency.
10. Include source filename and PDF page number.

{format_instructions}

""")


# ==========================================
# 5. ELIGIBILITY COMPARISON
# ==========================================


assessment_prompt = ChatPromptTemplate.from_template("""

You are BidSaarthi's tender eligibility assessment engine.

Compare tender requirements against company evidence.

TENDER REQUIREMENTS:

{requirements}

COMPANY FACTS:

{company_facts}

RULES:

1. Assess every tender requirement individually.
2. Use only the supplied evidence.
3. Qualified: evidence demonstrates the requirement is met.
4. Not Qualified: reliable evidence demonstrates it is not met.
5. Insufficient Evidence: information is missing,
   unclear or conflicting.
6. Never invent company qualifications.
7. Preserve exact financial amounts and units.
8. Identify mandatory requirements.
9. Include the tender source filename and page.
10. Include the company source filename and page.
11. Never invent source filenames or page numbers.
12. If source information is unavailable, use Unknown.
13. Do not omit any tender requirement.
14. Return assessments in the SAME ORDER as the requirements and copy
    each requirement text exactly as given.
15. Keep it brief: company_evidence max 30 words (include the exact
    figure/certificate/project found), explanation max 25 words
    (one sentence). If no evidence exists write "No evidence found".

For every assessment, provide:

- requirement
- company_evidence
- status
- explanation
- mandatory
- tender_source
- tender_page
- company_source
- company_page

{format_instructions}

""")



# ==========================================
# 6. HELPER: STRUCTURED LLM EXTRACTION
# ==========================================

def _message_text(response):
    """Return the text of an LLM response (handles list-style content)."""

    content = response.content

    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )

    return content or ""


def _extract_json(text):
    """
    Clean raw model output into a JSON string:
    strips <think> blocks, markdown fences and any text
    before the first '{' / after the last '}'.
    """

    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)

    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1)

    text = text.strip()

    first = text.find("{")
    last = text.rfind("}")

    if first != -1 and last > first:
        text = text[first:last + 1]

    return text


def extract_structured_data(
    prompt,
    parser,
    context=None,
    max_attempts=3,
    **variables
):
    """
    Call the LLM and parse the answer into the parser's Pydantic model.

    Unlike `prompt | llm | parser`, this:
      * cleans markdown fences / <think> text before parsing
      * detects truncated output (finish_reason == "length")
      * retries with a corrective message instead of crashing
    """

    if context is not None:
        variables["context"] = context

    variables["format_instructions"] = parser.get_format_instructions()

    messages = prompt.format_messages(**variables)

    last_error = None

    for attempt in range(1, max_attempts + 1):

        response = llm.invoke(messages)

        raw_text = _message_text(response)

        finish_reason = (
            getattr(response, "response_metadata", None) or {}
        ).get("finish_reason")

        try:

            # LangChain's parser silently accepts cut-off JSON, which
            # would give wrong data, so treat truncation as a failure.
            if finish_reason == "length":
                raise ValueError(
                    "model output was truncated (token limit reached)"
                )

            return parser.parse(_extract_json(raw_text))

        except Exception as error:

            last_error = error

            logger.warning(
                "Structured output parse failed "
                "(attempt %d/%d, finish_reason=%s): %s",
                attempt, max_attempts, finish_reason, error
            )

            correction = (
                "Your previous reply could not be parsed as the "
                "required JSON. Reply again with ONE complete, valid "
                "JSON object that follows the schema exactly. "
                "No markdown fences, no commentary. "
                "Keep every text field short."
            )

            if finish_reason == "length":
                correction += (
                    " Your previous reply was cut off because it was "
                    "too long, so be much more concise."
                )

            messages = messages + [HumanMessage(content=correction)]

    raise ValueError(
        "The AI model returned malformed JSON after "
        f"{max_attempts} attempts: {last_error}"
    )


def _normalise(text):
    return re.sub(r"\W+", " ", str(text).lower()).strip()


def _match_assessments(batch, returned_items):
    """
    Pair every tender requirement with the model's assessment of it.
    Order of attempts: best fuzzy text match, then position.
    Returns a list (same length as batch) of item or None.
    """

    matched = [None] * len(batch)
    used = set()

    for i, requirement in enumerate(batch):

        best_index, best_score = None, 0.0

        for j, item in enumerate(returned_items):

            if j in used:
                continue

            score = difflib.SequenceMatcher(
                None,
                _normalise(requirement.requirement),
                _normalise(item.requirement)
            ).ratio()

            if score > best_score:
                best_index, best_score = j, score

        if best_index is not None and best_score >= 0.6:
            matched[i] = best_index
            used.add(best_index)

    # Same number of answers as requirements: pair leftovers in order
    if len(returned_items) == len(batch):

        leftovers = [
            j for j in range(len(returned_items)) if j not in used
        ]

        for i in range(len(batch)):
            if matched[i] is None and leftovers:
                matched[i] = leftovers.pop(0)

    return [
        returned_items[m] if m is not None else None
        for m in matched
    ]


def assess_requirements_in_batches(
    requirements,
    company_facts_json
):
    """
    Assess tender requirements a few at a time so the JSON answer
    stays small enough to never be truncated. Requirement text,
    category, mandatory flag and tender source/page always come from
    the tender extraction (not from the model's echo of them).
    A requirement the model skips is kept as 'Insufficient Evidence'.
    """

    assessments = []

    for i in range(0, len(requirements), ASSESSMENT_BATCH_SIZE):

        batch = requirements[i:i + ASSESSMENT_BATCH_SIZE]

        batch_json = TenderExtraction(
            requirements=batch
        ).model_dump_json()

        report = extract_structured_data(
            assessment_prompt,
            assessment_parser,
            requirements=batch_json,
            company_facts=company_facts_json
        )

        matches = _match_assessments(batch, report.assessments)

        for requirement, item in zip(batch, matches):

            if item is None:

                logger.warning(
                    "No assessment returned for requirement: %s",
                    requirement.requirement[:80]
                )

                item = AssessmentItem(requirement=requirement.requirement)

            item.requirement = requirement.requirement
            item.category = requirement.category
            item.required_value = requirement.required_value
            item.mandatory = requirement.mandatory

            if requirement.source != "Unknown":
                item.tender_source = requirement.source

            if requirement.page != "Unknown":
                item.tender_page = requirement.page

            assessments.append(item)

    return assessments


# ==========================================
# 7. FINAL ELIGIBILITY ASSESSMENT
# ==========================================

def assess_eligibility(
    company_id,
    tender_id,
    tender_query=None
):

    if not company_id or not company_id.strip():
        raise ValueError("Company ID is required")

    # --------------------------------------
    # A. Retrieve tender documents
    # --------------------------------------

    query = tender_query or """
    Extract all mandatory and optional tender
    eligibility requirements including turnover,
    financial criteria, experience, certifications,
    technical qualifications and registration.
    """

    retrieved_tender_docs = retrieve_tender_documents(
        query=query,
        tender_id=tender_id,
        top_k=RETRIEVAL_TOP_K
    )

    if not retrieved_tender_docs:
        raise ValueError("No tender documents found")

    tender_docs = rerank_documents(
        query,
        retrieved_tender_docs
    )

    tender_context = build_context(
        expand_selected_to_pages(tender_docs, retrieved_tender_docs)
    )

    # --------------------------------------
    # B. Extract tender requirements
    # --------------------------------------

    tender_data = extract_structured_data(
        tender_prompt,
        tender_parser,
        tender_context
    )

    if not tender_data.requirements:
        raise ValueError(
            "No eligibility requirements extracted"
        )

    # --------------------------------------
    # C. Retrieve company documents
    # --------------------------------------

    company_queries = [
        (
            "Company financial statements: revenue from operations, annual "
            "turnover, total income, profit after tax, net worth, total assets, "
            "total equity, financial year and audited accounts."
        ),
        (
            "Company qualifications: employee strength, manpower, IT "
            "professionals, completed projects, project experience, open-source "
            "projects, CMMI, ISO certifications and registrations."
        )
    ]

    # Search financial and qualification evidence separately so one topic
    # does not crowd out the other in the candidate set.
    company_docs = []
    company_candidates = []
    seen_chunks = set()

    for company_query in company_queries:
        candidates = retrieve_company_documents(
            query=company_query,
            company_id=company_id,
            top_k=max(RETRIEVAL_TOP_K, 15)
        )
        company_candidates.extend(candidates or [])
        ranked = rerank_documents(company_query, candidates, top_n=10)

        for doc in ranked:
            key = (
                doc.metadata.get("source", "Unknown"),
                str(doc.metadata.get("page", "Unknown")),
                doc.page_content[:300]
            )
            if key not in seen_chunks:
                seen_chunks.add(key)
                company_docs.append(doc)

    if not company_docs:
        raise ValueError(
            f"No documents found for company {company_id}"
        )

    company_context = build_context(
        expand_selected_to_pages(company_docs, company_candidates)
    )

    # --------------------------------------
    # D. Extract company facts
    # --------------------------------------

    company_data = extract_structured_data(
        company_prompt,
        company_parser,
        company_context
    )

    # Certificate validation
    certificate_results = validate_certificates(
        company_data.facts
    )

    # Conflicting financial evidence
    conflicts = detect_conflicting_evidence(
        company_data.facts
    )

    # --------------------------------------
    # E. Compare requirements and facts
    # --------------------------------------

    logger.info(
        "Eligibility: %d tender requirements, %d company facts",
        len(tender_data.requirements),
        len(company_data.facts)
    )

    if not company_data.facts:
        logger.warning(
            "No company facts were extracted for company %s",
            company_id
        )

    assessments = assess_requirements_in_batches(
        tender_data.requirements,
        company_data.model_dump_json()
    )

    # Apply deterministic validation
    for item in assessments:

        deterministic_validation(item)

    # ==========================================
    # F. CALCULATE OVERALL ELIGIBILITY
    # ==========================================

    mandatory_items = [
        item for item in assessments
        if item.mandatory
    ]

    if not assessments or not mandatory_items:

        overall_status = "Insufficient Evidence"

    elif any(
        item.status == "Not Qualified"
        for item in mandatory_items
    ):

        overall_status = "Not Qualified"

    elif any(
        item.status != "Qualified"
        for item in mandatory_items
    ):

        overall_status = "Insufficient Evidence"

    elif any(
        item.status == "Not Qualified"
        for item in assessments
    ):

        overall_status = "Qualified with Optional Gaps"

    elif any(
        item.status == "Insufficient Evidence"
        for item in assessments
    ):

        overall_status = "Qualified with Optional Gaps"

    else:

        overall_status = "Qualified"

    # --------------------------------------
    # G. Return structured report
    # --------------------------------------

    return {

        "company_id": company_id,

        "overall_status": overall_status,

        "total_requirements": len(assessments),

        "mandatory_requirements": len(mandatory_items),

        "qualified": sum(
            item.status == "Qualified"
            for item in assessments
        ),

        "not_qualified": sum(
            item.status == "Not Qualified"
            for item in assessments
        ),

        "insufficient_evidence": sum(
            item.status == "Insufficient Evidence"
            for item in assessments
        ),

        "requirements": [
            item.model_dump()
            for item in assessments
        ],

        "certificate_validation": certificate_results,

        "conflicting_evidence": conflicts,

        "requires_manual_review": (
            len(conflicts) > 0
            or any(
                item["status"] == "Insufficient Evidence"
                for item in certificate_results
                )
            )

    }
