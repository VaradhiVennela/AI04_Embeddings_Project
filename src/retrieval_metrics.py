
import json
import hashlib
from pathlib import Path

from policy_rag import (
    retrieve,
    collection,
    RELEVANCE_THRESHOLD
)


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "outputs"
OUTPUT.mkdir(exist_ok=True)


# ----------------------------------------
# 1. TEN LABELLED QUESTIONS
# ----------------------------------------

TEST_CASES = [
    (
        "How many days of paid annual leave do employees receive per year?",
        "annual_leave.md",
        "Policy"
    ),
    (
        "How many days per week may employees work remotely?",
        "remote_work.md",
        "Policy"
    ),
    (
        "What is the deadline for submitting expense claims?",
        "expense_reimbursement.md",
        "Policy"
    ),
    (
        "What is the minimum employee password length?",
        "password_security.md",
        "Policy"
    ),
    (
        "How frequently must critical company data be backed up?",
        "data_backup.md",
        "Policy"
    ),
    (
        "How should employees apply for sick leave?",
        "sick_leave.md",
        "Procedure"
    ),
    (
        "How should employees record their attendance?",
        "working_hours.md",
        "Procedure"
    ),
    (
        "Where should new employees complete their assigned training modules?",
        "employee_onboarding.md",
        "Procedure"
    ),
    (
        "Who should employees contact to report a security incident?",
        "incident_reporting.md",
        "Procedure"
    ),
    (
        "Where should employees submit software installation requests?",
        "software_installation.md",
        "Procedure"
    )
]


# ----------------------------------------
# 2. GROUND-TRUTH CHUNK ID
# ----------------------------------------

def get_chunk_id(source, section):

    return hashlib.sha256(
        f"{source}:{section}".encode()
    ).hexdigest()


# ----------------------------------------
# 3. CORE METRIC FUNCTION
# ----------------------------------------

def evaluate_retrieval(results, k):
    if not results or k < 1:
        raise ValueError("Invalid results or k.")
    hits, reciprocal_ranks = [], []
    for result in results:
        relevant = set(result["relevant_ids"])
        retrieved = result["retrieved_ids"][:k]
        rank = next(
            (i for i, cid in enumerate(retrieved, 1)
             if cid in relevant), 0
        )
        hits.append(int(rank > 0))
        reciprocal_ranks.append(1 / rank if rank else 0)
    return {"hit_rate": sum(hits) / len(results),
            "mrr": sum(reciprocal_ranks) / len(results)}


# ----------------------------------------
# 4. VALIDATE METRIC CALCULATION
# ----------------------------------------

def test_metrics():

    sample = [
        {
            "relevant_ids": ["A"],
            "retrieved_ids": ["A", "B", "C", "D", "E"]
        },
        {
            "relevant_ids": ["F"],
            "retrieved_ids": ["A", "B", "C", "F", "E"]
        }
    ]

    at_3 = evaluate_retrieval(sample, 3)
    at_5 = evaluate_retrieval(sample, 5)

    assert at_3["hit_rate"] == 0.5
    assert at_3["mrr"] == 0.5

    assert at_5["hit_rate"] == 1.0
    assert at_5["mrr"] == 0.625

    print("Metric function validation: PASSED")


# ----------------------------------------
# 5. MAIN RETRIEVAL EXPERIMENT
# ----------------------------------------

def main():

    test_metrics()

    print("\n===== RETRIEVAL EVALUATION =====")
    print("Total questions:", len(TEST_CASES))
    print("Threshold:", RELEVANCE_THRESHOLD)

    results = []

    # Verify ground-truth IDs exist in ChromaDB.

    expected_ids = [
        get_chunk_id(source, section)
        for _, source, section in TEST_CASES
    ]

    stored_ids = set(
        collection.get(ids=expected_ids)["ids"]
    )

    if not set(expected_ids).issubset(stored_ids):
        raise RuntimeError(
            "Missing labelled chunks. "
            "Run policy_rag.py --ingest first."
        )

    for index, (query, source, section) in enumerate(
        TEST_CASES, start=1
    ):

        expected_id = get_chunk_id(
            source, section
        )

        print("\n" + "=" * 60)
        print("QUESTION:", index)
        print(query)
        print("Expected source:", source)
        print("Expected section:", section)

        # Retrieve once at k=5.
        # Reuse this ranking for both cutoffs.

        retrieved = retrieve(
            query,
            k=5,
            threshold=RELEVANCE_THRESHOLD
        )

        retrieved_ids = [
            chunk["chunk_id"]
            for chunk in retrieved
        ]

        rank = next(
            (
                i for i, chunk_id in enumerate(
                    retrieved_ids, start=1
                )
                if chunk_id == expected_id
            ),
            None
        )

        print("Relevant chunk rank:", rank)

        result = {
            "question_id": index,
            "query": query,
            "expected_source": source,
            "expected_section": section,
            "relevant_ids": [expected_id],
            "retrieved_ids": retrieved_ids,
            "retrieved_chunks": retrieved,
            "relevant_rank": rank
        }

        result["metrics_at_3"] = evaluate_retrieval(
            [result], 3
        )

        result["metrics_at_5"] = evaluate_retrieval(
            [result], 5
        )

        results.append(result)

        print("Metrics@3:", result["metrics_at_3"])
        print("Metrics@5:", result["metrics_at_5"])

    # ------------------------------------
    # 6. AGGREGATE METRICS
    # ------------------------------------

    metrics_3 = evaluate_retrieval(
        results, 3
    )

    metrics_5 = evaluate_retrieval(
        results, 5
    )

    # Threshold-aware evaluation:
    # keep only chunks accepted by Day 12 RAG.

    filtered_results = [
        {
            "relevant_ids": result["relevant_ids"],
            "retrieved_ids": [
                chunk["chunk_id"]
                for chunk in result["retrieved_chunks"]
                if chunk["accepted"]
            ]
        }
        for result in results
    ]

    summary = {
        "total_questions": len(results),
        "indexed_chunks": collection.count(),
        "raw_retrieval": {
            "k_3": metrics_3,
            "k_5": metrics_5
        },
        "threshold_filtered_retrieval": {
            "threshold": RELEVANCE_THRESHOLD,
            "k_3": evaluate_retrieval(
                filtered_results, 3
            ),
            "k_5": evaluate_retrieval(
                filtered_results, 5
            )
        },
        "hit_rate_improvement": round(
            metrics_5["hit_rate"]
            - metrics_3["hit_rate"], 4
        ),
        "mrr_improvement": round(
            metrics_5["mrr"]
            - metrics_3["mrr"], 4
        )
    }

    report = {
        "summary": summary,
        "results": results
    }

    output_file = (
        OUTPUT /
        "ai05_activity_04_hit_rate_mrr.json"
    )

    output_file.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\n===== FINAL EVALUATION SUMMARY =====")

    print(json.dumps(summary, indent=4))

    print("\nReport saved:", output_file)


if __name__ == "__main__":
    main()
