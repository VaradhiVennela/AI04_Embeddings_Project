
import json
import re
import argparse
import hashlib
from pathlib import Path

import chromadb

from embedding_service import embed, MODEL


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "knowledge_base"

DB_DIR = ROOT / "chroma_db"

OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

DIMENSIONS = 768

# Separate collections for different embedding models
model_hash = hashlib.sha256(
    f"{MODEL}:{DIMENSIONS}:SEMANTIC_SIMILARITY".encode()
).hexdigest()[:10]

COLLECTION_NAME = f"support_knowledge_{model_hash}"


# Initialize the persistent vector database
client = chromadb.PersistentClient(
    path=str(DB_DIR)
)


collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    embedding_function=None,
    configuration={
        "hnsw": {
            "space": "cosine"
        }
    }
)


# Load and chunk Markdown documents
def load_documents():

    files = sorted(DATA_DIR.glob("*.md"))

    if len(files) != 20:
        raise ValueError(
            f"Expected 20 documents, found {len(files)}."
        )

    chunks = []

    for file_path in files:

        content = file_path.read_text(
            encoding="utf-8"
        )

        category_match = re.search(
            r"^Category:\s*(.+)$",
            content,
            re.MULTILINE
        )

        if category_match is None:
            raise ValueError(
                f"Missing category: {file_path.name}"
            )

        category = category_match.group(1).strip()

        # Split using Markdown H2 headings
        sections = re.split(
            r"^##\s+(.+)$",
            content,
            flags=re.MULTILINE
        )

        for index in range(1, len(sections), 2):

            section = sections[index].strip()

            text = sections[index + 1].strip()

            if not text:
                continue

            chunk_id = hashlib.sha256(
                f"{file_path.name}:{section}".encode()
            ).hexdigest()

            chunks.append({
                "id": chunk_id,
                "text": text,
                "metadata": {
                    "source": file_path.name,
                    "section": section,
                    "category": category
                }
            })

    print("\n===== DOCUMENT LOADING =====")
    print("Total documents:", len(files))
    print("Total chunks:", len(chunks))

    return chunks


# Generate vectors and store them
def build_vector_database():

    chunks = load_documents()

    texts = [
        chunk["text"] for chunk in chunks
    ]

    print("\n===== GENERATING EMBEDDINGS =====")

    # Reuse batching and disk caching
    vectors = embed(texts)

    assert len(vectors) == len(chunks)

    assert all(
        len(vector) == DIMENSIONS
        for vector in vectors
    )

    print("\n===== STORING IN CHROMADB =====")

    collection.upsert(
        ids=[
            chunk["id"] for chunk in chunks
        ],
        documents=texts,
        embeddings=vectors,
        metadatas=[
            chunk["metadata"]
            for chunk in chunks
        ]
    )

    # Remove stale records if documents were changed
    expected_ids = {
        chunk["id"] for chunk in chunks
    }

    stored_ids = set(
        collection.get(include=[])["ids"]
    )

    stale_ids = stored_ids - expected_ids

    if stale_ids:
        collection.delete(ids=list(stale_ids))

    print("Collection:", COLLECTION_NAME)
    print("Stored records:", collection.count())
    print("Database path:", DB_DIR)

    assert collection.count() == len(chunks)

    print("Persistent database created successfully.")


# Semantic search with metadata filters
def similarity_search(
    query,
    category,
    section="Resolution",
    top_k=3
):

    filters = {
        "$and": [
            {
                "category": {
                    "$eq": category
                }
            },
            {
                "section": {
                    "$eq": section
                }
            }
        ]
    }

    query_vector = embed([query])

    results = collection.query(
        query_embeddings=query_vector,
        n_results=top_k,
        where=filters,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    retrieved = []

    for rank, (
        document,
        metadata,
        distance
    ) in enumerate(
        zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        ),
        start=1
    ):

        assert metadata["category"] == category
        assert metadata["section"] == section

        retrieved.append({
            "rank": rank,
            "document": document,
            "metadata": metadata,
            "cosine_distance": float(distance),
            "cosine_similarity": float(1 - distance)
        })

    return retrieved


def run_queries():

    queries = [
        {
            "query": (
                "How can I regain access after "
                "forgetting my password?"
            ),
            "category": "Account",
            "expected_source": "password_reset.md"
        },
        {
            "query": (
                "What should I do if I was charged "
                "twice for one transaction?"
            ),
            "category": "Billing",
            "expected_source": "duplicate_payment.md"
        },
        {
            "query": (
                "How can I resolve a package that "
                "has not arrived by its delivery date?"
            ),
            "category": "Delivery",
            "expected_source": "delayed_shipment.md"
        }
    ]

    reports = []
    top1_hits = 0
    top3_hits = 0

    for item in queries:

        print("\n" + "=" * 50)
        print("QUERY:", item["query"])
        print("CATEGORY FILTER:", item["category"])
        print("SECTION FILTER: Resolution")

        results = similarity_search(
            query=item["query"],
            category=item["category"]
        )

        for result in results:

            print("\nRank:", result["rank"])

            print(
                "Source:",
                result["metadata"]["source"]
            )

            print(
                "Section:",
                result["metadata"]["section"]
            )

            print(
                "Similarity:",
                round(
                    result["cosine_similarity"],
                    4
                )
            )

            print(
                "Content:",
                result["document"]
            )

        returned_sources = [
            result["metadata"]["source"]
            for result in results
        ]

        top1_correct = (
            bool(returned_sources)
            and returned_sources[0]
            == item["expected_source"]
        )

        top3_correct = (
            item["expected_source"]
            in returned_sources
        )

        top1_hits += int(top1_correct)
        top3_hits += int(top3_correct)

        reports.append({
            **item,
            "section_filter": "Resolution",
            "top1_correct": top1_correct,
            "top3_correct": top3_correct,
            "results": results
        })

    report = {
        "collection": COLLECTION_NAME,
        "embedding_model": MODEL,
        "stored_chunks": collection.count(),
        "total_queries": len(queries),
        "top1_hit_rate": top1_hits / len(queries),
        "top3_hit_rate": top3_hits / len(queries),
        "queries": reports
    }

    output_file = (
        OUTPUT_DIR /
        "activity_04_retrieval_report.json"
    )

    output_file.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\n===== RETRIEVAL EVALUATION =====")

    print(
        "Top-1 hit rate:",
        round(report["top1_hit_rate"] * 100, 2),
        "%"
    )

    print(
        "Top-3 hit rate:",
        round(report["top3_hit_rate"] * 100, 2),
        "%"
    )

    print("Metadata filters verified.")
    print("Retrieval report saved successfully.")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--query-only",
        action="store_true"
    )

    args = parser.parse_args()

    if not args.query_only:

        build_vector_database()

    else:

        print("\n===== PERSISTENCE VERIFICATION =====")
        print("Existing records:", collection.count())

        if collection.count() == 0:
            raise ValueError(
                "Database is empty. Build it first."
            )

    run_queries()


if __name__ == "__main__":
    main()
