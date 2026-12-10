
from qdrant_client.models import Filter, FilterSelector

from app.rag import client
from app.config import QDRANT_COLLECTION, COMPANY_COLLECTION


collections = [
    QDRANT_COLLECTION,
    COMPANY_COLLECTION
]

print("\nBefore cleanup:")

for collection in collections:

    if client.collection_exists(collection):

        count = client.count(
            collection_name=collection,
            exact=True
        ).count

        print(f"{collection}: {count} chunks")


confirm = input(
    "\nDelete ALL indexed chunks from both collections? (yes/no): "
)

if confirm.lower() == "yes":

    for collection in collections:

        if client.collection_exists(collection):

            client.delete(
                collection_name=collection,
                points_selector=FilterSelector(
                    filter=Filter()
                ),
                wait=True
            )

            print(f"Cleared: {collection}")

    print("\nAfter cleanup:")

    for collection in collections:

        if client.collection_exists(collection):

            count = client.count(
                collection_name=collection,
                exact=True
            ).count

            print(f"{collection}: {count} chunks")

    print("\nDatabase cleanup completed.")

else:

    print("\nCleanup cancelled.")
