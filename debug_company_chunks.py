
from app.rag import client, COMPANY_COLLECTION
from qdrant_client.models import Filter, FieldCondition, MatchValue

company_id = "COMP001"

company_filter = Filter(
    must=[
        FieldCondition(
            key="metadata.company_id",
            match=MatchValue(value=company_id)
        )
    ]
)

offset = None
all_chunks = []

while True:
    points, offset = client.scroll(
        collection_name=COMPANY_COLLECTION,
        scroll_filter=company_filter,
        limit=100,
        offset=offset,
        with_payload=True,
        with_vectors=False
    )

    all_chunks.extend(points)

    if offset is None:
        break

print("Total company chunks:", len(all_chunks))

keywords = [
    "revenue",
    "profit",
    "total assets",
    "total equity",
    "turnover",
    "2025-26",
    "2024-25"
]

print("\nFINANCIAL CONTENT INSPECTION\n")

for point in all_chunks:

    payload = point.payload or {}

    content = payload.get("page_content", "")
    metadata = payload.get("metadata", {})

    matched = [
        word for word in keywords
        if word.lower() in content.lower()
    ]

    if matched:
        print("-" * 60)
        print("Page:", metadata.get("page"))
        print("Matched:", matched)
        print("Content:", content[:1200])
