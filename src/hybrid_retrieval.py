
import json
import re
import time
import statistics
from pathlib import Path
from collections import defaultdict

import numpy as np

from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from embedding_service import embed

from chunking_comparison import (
    load_documents,
    create_chunks,
    index_chunks,
    TEST_QUERIES
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs"
OUTPUT.mkdir(exist_ok=True)

CANDIDATE_K = 10
FINAL_K = 3
RRF_K = 60

RERANKER_MODEL = (
    "cross-encoder/ms-marco-MiniLM-L6-v2"
)


# -----------------------------------------
# 1. TOKENIZATION
# -----------------------------------------

def tokenize(text):

    return re.findall(
        r"\b\w+\b",
        text.lower()
    )


# -----------------------------------------
# 2. BM25 INDEX
# -----------------------------------------

def build_bm25(chunks):

    tokenized_documents = [
        tokenize(chunk["text"])
        for chunk in chunks
    ]

    bm25 = BM25Okapi(tokenized_documents)

    print("BM25 indexed chunks:", len(chunks))

    return bm25


# -----------------------------------------
# 3. BM25 KEYWORD SEARCH
# -----------------------------------------

def bm25_search(query, bm25, chunks):

    query_tokens = tokenize(query)

    scores = bm25.get_scores(query_tokens)

    ranked_indices = sorted(
        range(len(chunks)),
        key=lambda i: (
            -float(scores[i]),
            chunks[i]["id"]
        )
    )

    results = []

    for index in ranked_indices:

        score = float(scores[index])

        # Exclude candidates with no positive
        # lexical relevance score.

        if score <= 0:
            continue

        chunk = chunks[index]

        results.append({
            "chunk_id": chunk["id"],
            "source": chunk["metadata"]["source"],
            "text": chunk["text"],
            "bm25_score": score,
            "rank": len(results) + 1
        })

        if len(results) == CANDIDATE_K:
            break

    return results


# -----------------------------------------
# 4. VECTOR SEARCH
# -----------------------------------------

def vector_search(collection, query_vector):

    raw_results = collection.query(
        query_embeddings=[query_vector],
        n_results=min(
            CANDIDATE_K,
            collection.count()
        ),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    results = []

    for index, chunk_id in enumerate(
        raw_results["ids"][0]
    ):

        metadata = (
            raw_results["metadatas"][0][index]
        )

        distance = (
            raw_results["distances"][0][index]
        )

        results.append({
            "chunk_id": chunk_id,
            "source": metadata["source"],
            "text": (
                raw_results["documents"][0][index]
            ),
            "vector_score": (
                1 - float(distance)
            ),
            "rank": index + 1
        })

    return results


# -----------------------------------------
# 5. RECIPROCAL RANK FUSION
# -----------------------------------------

def reciprocal_rank_fusion(
    bm25_results,
    vector_results
):

    scores = defaultdict(float)
    documents = {}
    rank_details = defaultdict(dict)

    rankings = {
        "bm25": bm25_results,
        "vector": vector_results
    }

    for method, ranking in rankings.items():

        seen = set()

        for rank, result in enumerate(
            ranking, start=1
        ):

            chunk_id = result["chunk_id"]

            if chunk_id in seen:
                continue

            seen.add(chunk_id)

            scores[chunk_id] += (
                1 / (RRF_K + rank)
            )

            documents[chunk_id] = {
                "chunk_id": chunk_id,
                "source": result["source"],
                "text": result["text"]
            }

            rank_details[chunk_id][method] = rank

    sorted_ids = sorted(
        scores,
        key=lambda chunk_id: (
            -scores[chunk_id],
            chunk_id
        )
    )

    fused_results = []

    for rank, chunk_id in enumerate(
        sorted_ids[:CANDIDATE_K],
        start=1
    ):

        fused_results.append({
            **documents[chunk_id],
            "rrf_score": scores[chunk_id],
            "bm25_rank": (
                rank_details[chunk_id].get("bm25")
            ),
            "vector_rank": (
                rank_details[chunk_id].get("vector")
            ),
            "rank": rank
        })

    return fused_results


# -----------------------------------------
# 6. CROSS-ENCODER RERANKING
# -----------------------------------------

def rerank(query, candidates, model):

    if not candidates:
        return []

    pairs = [
        (query, candidate["text"])
        for candidate in candidates
    ]

    scores = np.asarray(
        model.predict(
            pairs,
            show_progress_bar=False
        )
    ).reshape(-1)

    if len(scores) != len(candidates):
        raise ValueError(
            "Unexpected reranker output size."
        )

    if not np.isfinite(scores).all():
        raise ValueError(
            "Invalid reranker scores."
        )

    reranked = []

    for candidate, score in zip(
        candidates, scores
    ):

        reranked.append({
            **candidate,
            "original_rrf_rank": candidate["rank"],
            "reranker_score": float(score)
        })

    reranked.sort(
        key=lambda result: (
            -result["reranker_score"],
            result["original_rrf_rank"]
        )
    )

    for rank, result in enumerate(
        reranked, start=1
    ):

        result["rank"] = rank

    return reranked


# -----------------------------------------
# 7. RETRIEVAL EVALUATION
# -----------------------------------------

def evaluate(results, expected_source):

    reciprocal_rank = 0.0

    for rank, result in enumerate(
        results[:FINAL_K],
        start=1
    ):

        if result["source"] == expected_source:

            reciprocal_rank = 1 / rank

            break

    return {
        "hit_at_1": bool(
            results
            and results[0]["source"] == expected_source
        ),
        "hit_at_3": reciprocal_rank > 0,
        "reciprocal_rank_at_3": reciprocal_rank,
        "candidate_hit_at_10": any(
            result["source"] == expected_source
            for result in results[:CANDIDATE_K]
        )
    }


# -----------------------------------------
# 8. DISPLAY RESULTS
# -----------------------------------------

def display_results(method, results):

    print(f"\n{method.upper()}:")

    for result in results[:FINAL_K]:

        score = result.get(
            "reranker_score",
            result.get(
                "rrf_score",
                result.get(
                    "vector_score",
                    result.get("bm25_score")
                )
            )
        )

        print(
            result["rank"],
            result["source"],
            f"Score: {score:.6f}"
        )


# -----------------------------------------
# 9. MAIN EXPERIMENT
# -----------------------------------------

def main():

    print("\n===== HYBRID RETRIEVAL LAB =====")

    documents = load_documents()

    chunks = create_chunks(
        documents,
        "fixed"
    )

    collection = index_chunks(
        chunks,
        "fixed"
    )

    bm25 = build_bm25(chunks)

    print("\nLoading cross-encoder model...")

    reranker = CrossEncoder(
        RERANKER_MODEL,
        device="cpu"
    )

    print("Cross-encoder loaded successfully.")

    # Same query vectors for all relevant methods.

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

        start = time.perf_counter()

        bm25_results = bm25_search(
            query,
            bm25,
            chunks
        )

        vector_results = vector_search(
            collection,
            query_vectors[index]
        )

        hybrid_results = reciprocal_rank_fusion(
            bm25_results,
            vector_results
        )

        retrieval_seconds = round(
            time.perf_counter() - start,
            4
        )

        rerank_start = time.perf_counter()

        reranked_results = rerank(
            query,
            hybrid_results,
            reranker
        )

        reranking_seconds = round(
            time.perf_counter() - rerank_start,
            4
        )

        methods = {
            "bm25": bm25_results,
            "vector": vector_results,
            "hybrid_rrf": hybrid_results,
            "hybrid_reranked": reranked_results
        }

        metrics = {}

        for method, results in methods.items():

            display_results(method, results)

            metrics[method] = evaluate(
                results,
                expected_source
            )

        evaluations.append({
            "query": query,
            "expected_source": expected_source,
            "results": methods,
            "metrics": metrics,
            "retrieval_seconds": retrieval_seconds,
            "reranking_seconds": reranking_seconds
        })

    # -------------------------------------
    # 10. AGGREGATE METRICS
    # -------------------------------------

    summary = {}

    method_names = [
        "bm25",
        "vector",
        "hybrid_rrf",
        "hybrid_reranked"
    ]

    for method in method_names:

        method_metrics = [
            result["metrics"][method]
            for result in evaluations
        ]

        total = len(method_metrics)

        summary[method] = {
            "hit_rate_at_1": round(
                sum(
                    m["hit_at_1"]
                    for m in method_metrics
                ) / total, 4
            ),
            "hit_rate_at_3": round(
                sum(
                    m["hit_at_3"]
                    for m in method_metrics
                ) / total, 4
            ),
            "mrr_at_3": round(
                statistics.mean(
                    m["reciprocal_rank_at_3"]
                    for m in method_metrics
                ), 4
            ),
            "candidate_hit_rate_at_10": round(
                sum(
                    m["candidate_hit_at_10"]
                    for m in method_metrics
                ) / total, 4
            )
        }

    improved = sum(
        result["metrics"]["hybrid_reranked"][
            "reciprocal_rank_at_3"
        ]
        >
        result["metrics"]["hybrid_rrf"][
            "reciprocal_rank_at_3"
        ]
        for result in evaluations
    )

    worsened = sum(
        result["metrics"]["hybrid_reranked"][
            "reciprocal_rank_at_3"
        ]
        <
        result["metrics"]["hybrid_rrf"][
            "reciprocal_rank_at_3"
        ]
        for result in evaluations
    )

    report = {
        "configuration": {
            "documents": len(documents),
            "chunks": len(chunks),
            "queries": len(TEST_QUERIES),
            "candidate_k": CANDIDATE_K,
            "final_k": FINAL_K,
            "rrf_k": RRF_K,
            "reranker_model": RERANKER_MODEL,
            "device": "cpu"
        },
        "summary": summary,
        "reranking_analysis": {
            "queries_improved": improved,
            "queries_worsened": worsened,
            "queries_unchanged": (
                len(evaluations)
                - improved
                - worsened
            ),
            "average_reranking_seconds": round(
                statistics.mean(
                    result["reranking_seconds"]
                    for result in evaluations
                ), 4
            )
        },
        "evaluations": evaluations
    }

    output_file = (
        OUTPUT /
        "ai05_activity_02_hybrid_retrieval.json"
    )

    output_file.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\n===== FINAL RETRIEVAL COMPARISON =====")

    print(json.dumps(summary, indent=4))

    print("\n===== RERANKING ANALYSIS =====")

    print(json.dumps(
        report["reranking_analysis"],
        indent=4
    ))

    print("\nReport saved:", output_file)


if __name__ == "__main__":
    main()
