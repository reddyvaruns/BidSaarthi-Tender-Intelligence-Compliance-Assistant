
from app.rag import retrieve_company_documents

queries = [
    "What was Anmol India's revenue from operations in FY 2025-26?",
    "What was Anmol India's profit after tax in FY 2025-26?",
    "What were Anmol India's total assets as of 31 March 2026?",
    "What was Anmol India's total equity as of 31 March 2026?"
]

COMPANY_ID = "COMP001"

for query in queries:

    print("\n" + "=" * 80)
    print("QUERY:", query)
    print("=" * 80)

    docs = retrieve_company_documents(
        query=query,
        company_id=COMPANY_ID,
        top_k=15
    )

    for rank, doc in enumerate(docs, start=1):

        print(f"\nRank: {rank}")
        print("Page:", doc.metadata.get("page"))
        print("Source:", doc.metadata.get("source"))
        print("Content:", doc.page_content[:700])
