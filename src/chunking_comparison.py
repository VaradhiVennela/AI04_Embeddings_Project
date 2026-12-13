
import json
import hashlib
import statistics
from pathlib import Path

import chromadb

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

from embedding_service import embed
from embedding_similarity import MODEL


ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "hr_it_policies"
OUTPUT = ROOT / "outputs"
DB = ROOT / "chunking_chroma_db"

OUTPUT.mkdir(exist_ok=True)

TOP_K = 3

model_hash = hashlib.sha256(
    f"{MODEL}:768:SEMANTIC_SIMILARITY".encode()
).hexdigest()[:10]


# ----------------------------------------
# 1. LOAD DAY 12 DOCUMENTS
# ----------------------------------------

def load_documents():

    documents = []

    for path in sorted(DATA.glob("*.md")):

        text = path.read_text(
            encoding="utf-8"
        ).strip()

        if text:

            documents.append({
                "source": path.name,
                "text": text
            })

    if not documents:
        raise RuntimeError(
            "Day 12 policy documents not found."
        )

    return documents


# ----------------------------------------
# 2. FIXED CHARACTER CHUNKING
# ----------------------------------------

def fixed_chunking(text, size=500):

    return [
        text[i:i + size]
        for i in range(0, len(text), size)
    ]


# ----------------------------------------
# 3. RECURSIVE CHARACTER CHUNKING
# ----------------------------------------

recursive_splitter = (
    RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        length_function=len,
        separators=[
            "\n\n",
            "\n",
            " ",
            ""
        ],
        strip_whitespace=False
    )
)


def recursive_chunking(text):

    return recursive_splitter.split_text(text)


# ----------------------------------------
# 4. GENERATE CHUNKS AND METADATA
# ----------------------------------------

def create_chunks(documents, strategy):

    chunks = []

    for document in documents:

        text = document["text"]

        if strategy == "fixed":
            parts = fixed_chunking(text)

        elif strategy == "recursive":
            parts = recursive_chunking(text)

        else:
            raise ValueError("Unknown strategy.")

        for index, part in enumerate(parts):

            chunk_id = hashlib.sha256(
                (
                    f"{document['source']}:"
                    f"{index}"
                ).encode()
            ).hexdigest()

            chunks.append({
                "id": chunk_id,
                "text": part,
                "metadata": {
                    "source": document["source"],
                    "strategy": strategy,
                    "chunk_index": index,
                    "character_count": len(part)
                }
            })

    return chunks


# ----------------------------------------
# 5. CREATE SEPARATE VECTOR COLLECTIONS
# ----------------------------------------

db_client = chromadb.PersistentClient(
    path=str(DB)
)


def index_chunks(chunks, strategy):

    collection = (
        db_client.get_or_create_collection(
            name=(
                f"ai05_{strategy}_{model_hash}"
            ),
            embedding_function=None,
            configuration={
                "hnsw": {"space": "cosine"}
            }
        )
    )

    vectors = embed([
        chunk["text"] for chunk in chunks
    ])

    ids = [chunk["id"] for chunk in chunks]

    collection.upsert(
        ids=ids,
        documents=[
            chunk["text"] for chunk in chunks
        ],
        embeddings=vectors,
        metadatas=[
            chunk["metadata"] for chunk in chunks
        ]
    )

    # Remove chunks left from older runs

    stored_ids = set(collection.get()["ids"])
    stale_ids = list(stored_ids - set(ids))

    if stale_ids:
        collection.delete(ids=stale_ids)

    assert collection.count() == len(chunks)

    print(
        strategy,
        "indexed chunks:",
        collection.count()
    )

    return collection


# ----------------------------------------
# 6. FIVE EVALUATION QUESTIONS
# ----------------------------------------

TEST_QUERIES = [
    (
        "How many days of paid annual leave do employees receive per year?",
        "annual_leave.md"
    ),
    (
        "How many days per week may employees work remotely?",
        "remote_work.md"
    ),
    (
        "What is the deadline for submitting expense claims?",
        "expense_reimbursement.md"
    ),
    (
        "What is the minimum employee password length?",
        "password_security.md"
    ),
    (
        "How frequently must critical company data be backed up?",
        "data_backup.md"
    )
]


# ----------------------------------------
# 7. TOP-3 RETRIEVAL WITH SCORES
# ----------------------------------------

def search(collection, query_vector):

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=min(
            TOP_K,
            collection.count()
        ),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    retrieved = []

    for index, chunk_id in enumerate(
        results["ids"][0]
    ):

        metadata = results["metadatas"][0][index]

        similarity = (
            1 - float(
                results["distances"][0][index]
            )
        )

        retrieved.append({
            "rank": index + 1,
            "chunk_id": chunk_id,
            "source": metadata["source"],
            "text": results["documents"][0][index],
            "similarity": round(similarity, 6),
            "character_count": (
                metadata["character_count"]
            )
        })

    return retrieved


# ----------------------------------------
# 8. RETRIEVAL EVALUATION
# ----------------------------------------

def reciprocal_rank(results, expected_source):

    for result in results:

        if result["source"] == expected_source:
            return 1 / result["rank"]

    return 0.0


def chunk_statistics(chunks):

    lengths = [
        len(chunk["text"])
        for chunk in chunks
    ]

    return {
        "total_chunks": len(chunks),
        "average_characters": round(
            statistics.mean(lengths), 2
        ),
        "minimum_characters": min(lengths),
        "maximum_characters": max(lengths)
    }


# ----------------------------------------
# 9. MAIN COMPARISON
# ----------------------------------------

def main():

    documents = load_documents()

    print("\n===== CORPUS INFORMATION =====")
    print("Documents:", len(documents))
    print(
        "Longest document:",
        max(len(doc["text"]) for doc in documents)
    )

    fixed_chunks = create_chunks(
        documents, "fixed"
    )

    recursive_chunks = create_chunks(
        documents, "recursive"
    )

    fixed_stats = chunk_statistics(fixed_chunks)

    recursive_stats = chunk_statistics(
        recursive_chunks
    )

    fixed_collection = index_chunks(
        fixed_chunks, "fixed"
    )

    recursive_collection = index_chunks(
        recursive_chunks, "recursive"
    )

    # Reuse exactly the same query embeddings
    # for both retrieval strategies.

    query_vectors = embed([
        query for query, _ in TEST_QUERIES
    ])

    evaluations = []

    for index, (query, expected_source) in enumerate(
        TEST_QUERIES
    ):

        print("\n" + "=" * 60)
        print("Query:", query)
        print("Expected source:", expected_source)

        fixed_results = search(
            fixed_collection,
            query_vectors[index]
        )

        recursive_results = search(
            recursive_collection,
            query_vectors[index]
        )

        print("\nFIXED CHUNKING:")

        for result in fixed_results:

            print(
                result["rank"],
                result["source"],
                result["similarity"]
            )

        print("\nRECURSIVE CHUNKING:")

        for result in recursive_results:

            print(
                result["rank"],
                result["source"],
                result["similarity"]
            )

        fixed_rr = reciprocal_rank(
            fixed_results, expected_source
        )

        recursive_rr = reciprocal_rank(
            recursive_results, expected_source
        )

        same_ranking = (
            [r["chunk_id"] for r in fixed_results]
            ==
            [r["chunk_id"] for r in recursive_results]
        )

        evaluations.append({
            "query": query,
            "expected_source": expected_source,
            "fixed_results": fixed_results,
            "recursive_results": recursive_results,
            "fixed_hit_at_3": fixed_rr > 0,
            "recursive_hit_at_3": recursive_rr > 0,
            "fixed_reciprocal_rank": fixed_rr,
            "recursive_reciprocal_rank": recursive_rr,
            "identical_ranking": same_ranking
        })

    total = len(evaluations)

    identical_chunks = (
        [
            (c["id"], c["text"])
            for c in fixed_chunks
        ]
        ==
        [
            (c["id"], c["text"])
            for c in recursive_chunks
        ]
    )

    summary = {
        "documents": len(documents),
        "queries": total,
        "top_k": TOP_K,
        "fixed_chunking": fixed_stats,
        "recursive_chunking": recursive_stats,
        "fixed_hit_rate_at_3": round(
            sum(
                r["fixed_hit_at_3"]
                for r in evaluations
            ) / total, 4
        ),
        "recursive_hit_rate_at_3": round(
            sum(
                r["recursive_hit_at_3"]
                for r in evaluations
            ) / total, 4
        ),
        "fixed_mrr_at_3": round(
            statistics.mean(
                r["fixed_reciprocal_rank"]
                for r in evaluations
            ), 4
        ),
        "recursive_mrr_at_3": round(
            statistics.mean(
                r["recursive_reciprocal_rank"]
                for r in evaluations
            ), 4
        ),
        "identical_chunks": identical_chunks,
        "identical_query_rankings": sum(
            r["identical_ranking"]
            for r in evaluations
        )
    }

    report = {
        "configuration": {
            "embedding_model": MODEL,
            "embedding_dimensions": 768,
            "fixed_size": 500,
            "fixed_overlap": 0,
            "recursive_size": 800,
            "recursive_overlap": 100
        },
        "summary": summary,
        "evaluations": evaluations
    }

    output_path = (
        OUTPUT / "ai05_activity_01_chunking_report.json"
    )

    output_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\n===== FINAL COMPARISON =====")

    print(json.dumps(summary, indent=4))

    print("\nReport saved:", output_path)


if __name__ == "__main__":
    main()
