import sys
from pathlib import Path

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))




import os
import requests
import streamlit as st
from dotenv import load_dotenv
from app.report_generator import generate_eligibility_pdf
from app.config import (
    QDRANT_COLLECTION,
    COMPANY_COLLECTION
)
from app.rag import client

load_dotenv()

# ==========================================
# 1. CONFIGURATION
# ==========================================

API_URL = os.getenv(
    "BIDSAARTHI_API_URL",
    "http://127.0.0.1:8000"
)

st.set_page_config(
    page_title="BidSaarthi | Tender Intelligence",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded"
)



# ==========================================
# HELPER: SAFE HTML RENDERING
# ==========================================
# Markdown treats lines indented by 4+ spaces as code blocks and
# blank lines as the end of an HTML block. This helper removes
# indentation and blank lines so the HTML always renders correctly.

def render_html(html: str):
    cleaned = "".join(
        line.strip() for line in html.splitlines() if line.strip()
    )
    st.markdown(cleaned, unsafe_allow_html=True)


# ==========================================
# 2. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

/* Main application */
.stApp {
    background-color: #F5F7FB;
    color: #172033;
}

/* Header */
header[data-testid="stHeader"] {
    background: transparent;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #111827;
}

section[data-testid="stSidebar"] * {
    color: #E5E7EB;
}

/* Sidebar buttons */
section[data-testid="stSidebar"] .stButton button {
    background: #24344C;
    color: white;
    border: 1px solid #34445C;
    border-radius: 8px;
}

section[data-testid="stSidebar"] .stButton button:hover {
    background: #345078;
    border-color: #60A5FA;
}

/* Main title */
.main-title {
    font-size: 32px;
    font-weight: 750;
    color: #172033;
    letter-spacing: -1px;
}

.subtitle {
    color: #64748B;
    font-size: 14px;
}

/* Cards */
.metric-card {
    background: white;
    padding: 18px;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
}

.metric-label {
    color: #64748B;
    font-size: 13px;
}

.metric-value {
    color: #172033;
    font-size: 23px;
    font-weight: 700;
    margin-top: 5px;
}

/* Section heading */
.section-heading {
    color: #172033;
    font-size: 19px;
    font-weight: 650;
}

/* Chat input */
.stChatInput textarea {
    background: white !important;
    color: #172033 !important;
}

/* Buttons */
.stButton button {
    border-radius: 8px;
    font-weight: 600;
}

/* Expanders */
div[data-testid="stExpander"] {
    background: white;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
}

/* ---------- Sidebar file uploader (dark theme) ---------- */
section[data-testid="stSidebar"] [data-testid="stFileUploader"] {
    background: transparent !important;
}

/* Label: "Upload government tender PDF" */
section[data-testid="stSidebar"] [data-testid="stFileUploader"] label,
section[data-testid="stSidebar"] [data-testid="stFileUploader"] label * {
    color: #E5E7EB !important;
}

/* Drop zone box */
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
    background: #1F2937 !important;
    border: 1px dashed #475569 !important;
    border-radius: 10px !important;
}

/* All text and icons inside the drop zone */
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] * {
    color: #CBD5E1 !important;
}

/* "200MB per file • PDF" helper text */
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] small {
    color: #94A3B8 !important;
}

/* Upload button inside the drop zone */
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {
    background: #24344C !important;
    border: 1px solid #34445C !important;
    border-radius: 8px !important;
}

section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button * {
    color: #FFFFFF !important;
}

/* Selected file name after choosing a PDF */
section[data-testid="stSidebar"] [data-testid="stFileUploaderFile"] * {
    color: #E5E7EB !important;
}

/* ---------- Sidebar alerts (st.success / st.error / st.warning) ---------- */
section[data-testid="stSidebar"] div[data-testid="stAlert"] * {
    color: #172033 !important;
}


/* ---------- Sidebar text input (dark theme) ---------- */

/* Outer wrapper, inner wrapper and the input itself */
section[data-testid="stSidebar"] [data-testid="stTextInput"] > div,
section[data-testid="stSidebar"] [data-testid="stTextInput"] div[data-baseweb="base-input"],
section[data-testid="stSidebar"] [data-testid="stTextInput"] div[data-baseweb="input"],
section[data-testid="stSidebar"] [data-testid="stTextInput"] input {
    background: #1F2937 !important;
    background-color: #1F2937 !important;
}

/* Border and rounded corners on the visible box */
section[data-testid="stSidebar"] [data-testid="stTextInput"] div[data-baseweb="input"] {
    border: 1px dashed #475569 !important;
    border-radius: 10px !important;
}

/* Typed text */
section[data-testid="stSidebar"] [data-testid="stTextInput"] input {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

/* Placeholder text: "e.g. ABC001" */
section[data-testid="stSidebar"] [data-testid="stTextInput"] input::placeholder {
    color: #94A3B8 !important;
    -webkit-text-fill-color: #94A3B8 !important;
    opacity: 1 !important;
}

/* Focus state: blue border instead of red */
section[data-testid="stSidebar"] [data-testid="stTextInput"] div[data-baseweb="input"]:focus-within {
    border: 1px solid #60A5FA !important;
    box-shadow: none !important;
}


/* ---------- Sidebar: stop browser autofill turning inputs white ---------- */
/* Chrome/Edge repaint autofilled inputs light blue and ignore normal
   background rules, so the colour is painted over with an inset shadow. */
section[data-testid="stSidebar"] input:-webkit-autofill,
section[data-testid="stSidebar"] input:-webkit-autofill:hover,
section[data-testid="stSidebar"] input:-webkit-autofill:focus,
section[data-testid="stSidebar"] input:-webkit-autofill:active {
    -webkit-box-shadow: 0 0 0 1000px #1F2937 inset !important;
    box-shadow: 0 0 0 1000px #1F2937 inset !important;
    -webkit-text-fill-color: #FFFFFF !important;
    caret-color: #FFFFFF !important;
    transition: background-color 9999s ease-in-out 0s !important;
}

/* ---------- Sidebar: uploaded file chips ---------- */
section[data-testid="stSidebar"] [data-testid="stFileChip"],
section[data-testid="stSidebar"] [data-testid="stFileUploaderFile"] {
    background: #111827 !important;
    border: 1px solid #34445C !important;
    border-radius: 8px !important;
}

section[data-testid="stSidebar"] [data-testid="stFileChip"] *,
section[data-testid="stSidebar"] [data-testid="stFileUploaderFile"] *,
section[data-testid="stSidebar"] [data-testid="stFileUploaderFileData"] {
    background: transparent !important;
    color: #E5E7EB !important;
}

section[data-testid="stSidebar"] [data-testid="stFileChipName"] {
    color: #E5E7EB !important;
}

section[data-testid="stSidebar"] [data-testid="stFileChip"] small,
section[data-testid="stSidebar"] [data-testid="stFileUploaderFile"] small {
    color: #94A3B8 !important;
}

/* Remove (x) button on the file chip */
section[data-testid="stSidebar"] [data-testid="stFileUploaderDeleteBtn"],
section[data-testid="stSidebar"] [data-testid="stFileUploaderDeleteBtn"] button,
section[data-testid="stSidebar"] [data-testid="stFileChipDeleteBtn"],
section[data-testid="stSidebar"] [data-testid="stFileChipDeleteBtn"] button {
    background: transparent !important;
    border: none !important;
}

/* ---------- Backend status (same look as sidebar buttons) ---------- */
.status-ok,
.status-bad {
    background: #24344C;
    border: 1px solid #34445C;
    border-radius: 8px;
    padding: 14px 16px;
    text-align: center;
    font-size: 15px;
    font-weight: 600;
    color: #FFFFFF !important;
}

/* Colored dot to show the status */
.status-ok::before,
.status-bad::before {
    content: "● ";
}

.status-ok::before  { color: #4ADE80; }
.status-bad::before { color: #F87171; }

/* Divider */
hr {
    border-color: #E2E8F0;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. SESSION STATE
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []

# ==========================================
# 4. API HEALTH CHECK
# ==========================================

def check_api():
    try:
        response = requests.get(
            f"{API_URL}/health",
            timeout=5
        )
        return response.status_code == 200
    except requests.RequestException:
        return False


# ==========================================
# 5. DOCUMENT INGESTION
# ==========================================

def upload_document(uploaded_file, tender_id):
    try:
        response = requests.post(
            f"{API_URL}/ingest",
            data={
                "tender_id": tender_id
            },
            files={
                "file": (
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                    "application/pdf"
                )
            },
            timeout=600
        )

        response.raise_for_status()
        return response.json()

    except requests.RequestException as error:
        raise RuntimeError(str(error))


def upload_company_document(uploaded_file, company_id):
    try:
        response = requests.post(
            f"{API_URL}/ingest/company",
            data={"company_id": company_id},
            files={
                "file": (
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                    "application/pdf"
                )
            },
            timeout=600
        )
        response.raise_for_status()
        return response.json()

    except requests.HTTPError as error:
        detail = error.response.text if error.response is not None else ""
        raise RuntimeError(f"{error} | {detail}")

    except requests.RequestException as error:
        raise RuntimeError(str(error))


def upload_multiple_documents(uploaded_files, identifier, upload_function):
    failures = []

    for uploaded_file in uploaded_files:
        try:
            result = upload_function(uploaded_file, identifier)

            if not isinstance(result, dict):
                raise RuntimeError("The server returned an invalid response.")

            if result.get("status") not in {"indexed", "duplicate"}:
                raise RuntimeError(
                    result.get("message", "The document could not be uploaded.")
                )

        except Exception as error:
            failures.append((uploaded_file.name, str(error)))

    return failures


# ==========================================
# 6. CHAT API
# ==========================================


def get_answer(question):

    try:
        response = requests.post(
            f"{API_URL}/chat",
            json={"question": question},
            timeout=180
        )

        if not response.ok:
            try:
                error_detail = response.json().get(
                    "detail", response.text
                )
            except ValueError:
                error_detail = response.text

            raise RuntimeError(
                f"Backend Error ({response.status_code}): "
                f"{error_detail}"
            )

        return response.json()

    except requests.RequestException as error:
        raise RuntimeError(f"API Connection Error: {error}")


def get_company_answer(question, company_id):

    try:
        response = requests.post(
            f"{API_URL}/company/chat",
            json={
                "question": question,
                "company_id": company_id
            },
            timeout=180
        )

        response.raise_for_status()
        return response.json()

    except requests.RequestException as error:
        raise RuntimeError(f"Company API Error: {error}")

# ==========================================
# ELIGIBILITY ASSESSMENT API
# ==========================================


def assess_eligibility_api(
    company_id,
    tender_id,
    tender_query
):

    response = None

    try:

        response = requests.post(
            f"{API_URL}/eligibility/assess",

            json={
                "company_id": company_id,
                "tender_id": tender_id,
                "tender_query": tender_query
            },

            timeout=300
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as error:

        detail = str(error)

        if response is not None:

            try:
                detail = response.json().get(
                    "detail", detail
                )
            except ValueError:
                pass

        raise RuntimeError(detail)





# ==========================================
# HELPER: METRIC CARD
# ==========================================

def metric_card(label, value):
    render_html(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
    </div>
    """)


# ==========================================
# HELPER: RENDER SOURCES
# ==========================================

def render_sources(sources, retrieved, reranked):
    if sources:
        with st.expander(f"📚 View Sources ({len(sources)})"):
            for index, source in enumerate(sources, start=1):
                st.markdown(
                    f"**Source {index}:** "
                    f"{source.get('filename', 'Unknown')}"
                )
                st.caption(
                    f"Page: {source.get('page', 'Unknown')} "
                    f"| Rerank score: "
                    f"{source.get('rerank_score', 'N/A')}"
                )
                st.write(source.get("content", ""))
                st.divider()

        st.caption(
            f"Retrieved: {retrieved} | Reranked: {reranked}"
        )


# ==========================================
# 7. SIDEBAR
# ==========================================

with st.sidebar:

    render_html("""
    <div style="padding:10px 0 20px 0;">
        <div style="display:flex;align-items:center;gap:12px;">
            <div style="background:#2563EB;padding:10px;border-radius:10px;font-size:22px;">
                🏛️
            </div>
            <div>
                <div style="font-size:23px;font-weight:750;color:white;">
                    BidSaarthi
                </div>
                <div style="font-size:10px;letter-spacing:1.5px;color:#94A3B8;">
                    TENDER INTELLIGENCE
                </div>
            </div>
        </div>
    </div>
    """)

    st.divider()

    st.markdown("### WORKSPACE")

    st.markdown("📄  Document Intelligence")
    st.markdown("💬  Tender Assistant")
    st.markdown("🏢  Eligibility Assessment")

    st.divider()

    st.markdown("### Tender documents")
    st.caption("Upload one or more PDFs for the same tender.")

    tender_id = st.text_input(
    "Tender ID",
    placeholder="e.g. TND001"
    )

    tender_files = st.file_uploader(
        "Upload tender PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        help="Select one or more PDF files. All files will use this Tender ID."
    )

    if st.button(
        "⬆️  Upload Tender Documents",
        use_container_width=True,
        disabled=not tender_id.strip() or not tender_files
    ):
        with st.spinner("Uploading tender documents..."):
            failures = upload_multiple_documents(
                tender_files,
                tender_id.strip(),
                upload_document
            )

        if failures:
            st.error("Some tender documents could not be uploaded.")
            for filename, error in failures:
                st.caption(f"{filename}: {error}")
        else:
            st.success("Upload Completed Successfully")


    st.divider()

    st.markdown("### 🏢 Company documents")
    st.caption("Upload supporting PDFs for the same company.")

    company_id = st.text_input(
        "Company ID",
        placeholder="e.g. ABC001"
    )

    company_files = st.file_uploader(
        "Upload company PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        key="company_uploader",
        help="Select one or more PDFs. All files will use this Company ID."
    )

    if st.button(
        "🏢  Upload Company Documents",
        use_container_width=True,
        disabled=not company_id.strip() or not company_files
    ):
        with st.spinner("Uploading company documents..."):
            failures = upload_multiple_documents(
                company_files,
                company_id.strip(),
                upload_company_document
            )

        if failures:
            st.error("Some company documents could not be uploaded.")
            for filename, error in failures:
                st.caption(f"{filename}: {error}")
        else:
            st.success("Upload Completed Successfully")

    st.divider()

    if check_api():
        render_html('<div class="status-ok">Backend Connected</div>')
    else:
        render_html('<div class="status-bad">Backend Disconnected</div>')

    st.caption("Powered by FastAPI + Qdrant + Groq")

    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ==========================================
# 8. MAIN DASHBOARD HEADER
# ==========================================

render_html(
    '<div class="main-title">Tender Intelligence Workspace</div>'
)

render_html(
    '<div class="subtitle">'
    'Analyze government tenders, understand eligibility requirements '
    'and retrieve critical compliance information.'
    '</div>'
)

st.write("")


# ==========================================
# 9. DASHBOARD METRICS
# ==========================================


# ==========================================
# QDRANT DOCUMENT COUNT
# ==========================================

try:
    tender_count = (
        client.count(collection_name=QDRANT_COLLECTION, exact=True).count
        if client.collection_exists(QDRANT_COLLECTION)
        else 0
    )
    company_count = (
        client.count(collection_name=COMPANY_COLLECTION, exact=True).count
        if client.collection_exists(COMPANY_COLLECTION)
        else 0
    )
    total_chunks = tender_count + company_count
except Exception:
    total_chunks = None
    st.caption("Live document counts are temporarily unavailable.")

col1, col2, col3 = st.columns(3)

with col1:
    metric_card(
        "Indexed Chunks",
        total_chunks if total_chunks is not None else "Unavailable"
    )

with col2:
    metric_card("Retrieval Architecture", "Hybrid RAG")

with col3:
    metric_card("Answer Generation", "Groq LLM")



# ==========================================
# 10. CHAT INTERFACE
# ==========================================



# ==========================================
# ELIGIBILITY ASSESSMENT DASHBOARD
# ==========================================

st.divider()

st.markdown(
    '<div class="section-heading">'
    '🏢 Company Eligibility Assessment'
    '</div>',
    unsafe_allow_html=True
)

st.caption(
    "Compare company qualifications against government "
    "tender requirements using AI-powered document analysis."
)

# Reuse existing sidebar company_id
if not company_id or not company_id.strip():

    st.warning(
        "Enter your Company ID in the sidebar to continue."
    )

else:

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("**Selected Company**")

        st.info(f"Company ID: {company_id.strip()}")

        tender_id_input = st.text_input(
            "Tender ID for Assessment",
            placeholder="Enter uploaded Tender ID"
        )

    with col2:

        st.markdown("**Assessment Engine**")

        st.info("Hybrid RAG + LLM + Evidence Matching")

    tender_query = st.text_area(
        "Assessment instructions",
        value=(
            "Analyze all tender eligibility requirements, "
            "including financial, technical, experience "
            "and certification criteria."
        ),
        height=100
    )

    assess_button = st.button(
        "🔍 Assess Tender Eligibility",
        type="primary",
        use_container_width=True
    )

    if assess_button:

        with st.spinner(
            "Analyzing tender and company documents..."
        ):

            try:

                if not tender_id_input.strip():

                    st.warning("Please enter a Tender ID.")

                else:

                    result = assess_eligibility_api(
                        company_id.strip(),
                        tender_id_input.strip(),
                        tender_query
                    )

                    st.session_state.eligibility_result = result

            except Exception as error:

                st.error(str(error))

    # Display assessment result
    if "eligibility_result" in st.session_state:

        result = st.session_state.eligibility_result

        st.divider()

        st.markdown("### Assessment Summary")

        status = result.get(
            "overall_status",
            "Insufficient Evidence"
        )

        status_colors = {
            "Qualified": "green",
            "Not Qualified": "red",
            "Insufficient Evidence": "orange",
            "Qualified with Optional Gaps": "orange"
        }

        st.markdown(
            f"**Overall Status:** :"
            f"{status_colors.get(status, 'orange')}[{status}]"
        )

        col1, col2, col3, col4 = st.columns(4)

        metrics = [
            ("Total Requirements", "total_requirements"),
            ("Qualified", "qualified"),
            ("Not Qualified", "not_qualified"),
            ("Insufficient Evidence", "insufficient_evidence")
        ]

        for column, (label, key) in zip(
            [col1, col2, col3, col4],
            metrics
        ):

            with column:

                st.metric(
                    label,
                    result.get(key, 0)
                )

        st.divider()

        st.markdown("### Requirement-wise Report")

        requirements = result.get(
            "requirements", []
        )

        status_icons = {
            "Qualified": "✅ Qualified",
            "Not Qualified": "❌ Not Qualified",
            "Insufficient Evidence": "⚠️ Insufficient Evidence"
        }

        def shorten(text, limit):

            text = " ".join(str(text or "").split())

            if len(text) <= limit:
                return text

            return text[:limit - 1].rstrip() + "…"

        def source_label(source, page):

            if not source or source == "Unknown":
                return "—"

            return f"{source}, p.{page}"

        if requirements:

            report_rows = [
                {
                    "#": index,
                    "Requirement": shorten(
                        item.get("requirement"), 110
                    ),
                    "Type": (
                        "Mandatory"
                        if item.get("mandatory")
                        else "Optional"
                    ),
                    "Status": status_icons.get(
                        item.get("status"),
                        "⚠️ Insufficient Evidence"
                    ),
                    "Company Evidence": shorten(
                        item.get("company_evidence"), 90
                    ),
                    "Tender Ref": source_label(
                        item.get("tender_source"),
                        item.get("tender_page")
                    ),
                    "Company Ref": source_label(
                        item.get("company_source"),
                        item.get("company_page")
                    )
                }
                for index, item in enumerate(
                    requirements, start=1
                )
            ]

            st.dataframe(
                report_rows,
                hide_index=True,
                use_container_width=True,
                column_config={
                    "#": st.column_config.NumberColumn(
                        width="small"
                    ),
                    "Requirement": st.column_config.TextColumn(
                        width="large"
                    ),
                    "Type": st.column_config.TextColumn(
                        width="small"
                    ),
                    "Status": st.column_config.TextColumn(
                        width="medium"
                    ),
                    "Company Evidence": st.column_config.TextColumn(
                        width="large"
                    )
                }
            )

            # Action items: mandatory requirements that are not met
            action_items = [
                (index, item)
                for index, item in enumerate(
                    requirements, start=1
                )
                if item.get("mandatory")
                and item.get("status") != "Qualified"
            ]

            if action_items:

                st.markdown("**Needs attention (mandatory):**")

                for index, item in action_items:

                    st.markdown(
                        f"- **#{index}** "
                        f"{shorten(item.get('requirement'), 100)} "
                        f"— {item.get('status')}"
                    )

            with st.expander("Short notes per requirement"):

                for index, item in enumerate(
                    requirements, start=1
                ):

                    st.markdown(
                        f"**{index}.** "
                        f"{shorten(item.get('explanation'), 200)}"
                    )

        else:

            st.info("No requirement-wise results available.")

        st.download_button(
            label="📥 Download Assessment Report (JSON)",
            data=__import__("json").dumps(
                result,
                indent=4,
                ensure_ascii=False
            ),
            file_name=f"{company_id}_eligibility_report.json",
            mime="application/json",
            use_container_width=True
            )



            # ==========================================
            # DOWNLOAD PROFESSIONAL PDF REPORT
            # ==========================================

        pdf_report = generate_eligibility_pdf(
                result=result,
                tender_id=tender_id_input.strip()
            )

        st.download_button(
                label="📄 Download Professional PDF Report",
                data=pdf_report,
                file_name=(
                    f"{company_id}_{tender_id_input}_"
                    "eligibility_report.pdf"
                ),
                mime="application/pdf",
                use_container_width=True
            )





render_html(
    '<div class="section-heading">💬 Tender Assistant</div>'
)

st.caption(
    "Ask questions about eligibility, technical specifications, "
    "financial requirements and compliance."
)

# Display previous conversation
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant":
            render_sources(
                message.get("sources", []),
                message.get("retrieved_chunks", 0),
                message.get("reranked_chunks", 0)
            )


# ==========================================
# 11. USER QUESTION
# ==========================================

chat_mode = st.radio(
    "Search Documents",
    ["Tender Documents", "Company Documents"],
    horizontal=True
)

question = st.chat_input("Ask your question...")

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    spinner_message = (
        "Searching tender documents and generating answer..."
        if chat_mode == "Tender Documents"
        else "Searching company documents and generating answer..."
    )

    with st.chat_message("assistant"):
        with st.spinner(spinner_message):
            try:
                if chat_mode == "Tender Documents":

                    result = get_answer(question)

                else:

                    if not company_id.strip():
                        raise ValueError("Please enter your Company ID in the sidebar.")

                    result = get_company_answer(
                        question,
                        company_id.strip()
                    )

                answer = result.get("answer", "No answer generated.")
                sources = result.get("sources", [])
                retrieved = result.get("retrieved_chunks", 0)
                reranked = result.get("reranked_chunks", 0)

                st.markdown(answer)
                render_sources(sources, retrieved, reranked)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "retrieved_chunks": retrieved,
                    "reranked_chunks": reranked
                })

            except Exception as error:
                error_message = f"Unable to generate answer: {error}"
                st.error(error_message)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_message,
                    "sources": []
                })