
import argparse
import hashlib
import json
import re
import statistics
import time
from pathlib import Path

import numpy as np

from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from google.genai import types

from embedding_service import embed, LAST_STATS
from embedding_similarity import MODEL

from policy_rag import (
    collection,
    client,
    LLM_MODEL,
    SYSTEM_PROMPT,
    PolicyAnswer,
    FALLBACK,
    RELEVANCE_THRESHOLD
)


ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "ai05_rag_v2_questions.json"

OUTPUT = ROOT / "outputs"
OUTPUT.mkdir(exist_ok=True)

CHECKPOINT = OUTPUT / "ai05_activity_05_checkpoint.json"

REPORT = OUTPUT / "ai05_activity_05_rag_v2_report.json"

LOG = OUTPUT / "ai05_activity_05_test_log.txt"

CANDIDATE_K = 10
TOP_K = 4
RRF_K = 60

RERANKER_MODEL = (
    "cross-encoder/ms-marco-MiniLM-L6-v2"
)

MODES = ("v1", "v2")

# Assumed generation prices in USD per million tokens.
# Verify against your applicable billing rates.

RATES = {
    "gemini-3.1-flash-lite": (0.25, 1.50)
}


# -----------------------------------------
# 1. HELPER FUNCTIONS
# -----------------------------------------

def save_json(path, data):

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    temporary.write_text(
        json.dumps(data, indent=4),
        encoding="utf-8"
    )

    temporary.replace(path)


def tokenize(text):

    return re.findall(
        r"\b\w+\b",
        text.lower()
    )


def chunk_id(source, section):

    return hashlib.sha256(
        f"{source}:{section}".encode()
    ).hexdigest()


def mean(values):

    return round(
        statistics.mean(values), 6
    ) if values else None


# -----------------------------------------
# 2. RECIPROCAL RANK FUSION
# -----------------------------------------

def reciprocal_rank_fusion(rankings):

    scores = {}

    for ranking in rankings:

        unique_ids = list(
            dict.fromkeys(ranking)
        )

        for rank, cid in enumerate(
            unique_ids, start=1
        ):

            scores[cid] = (
                scores.get(cid, 0.0)
                + 1 / (RRF_K + rank)
            )

    ranked = sorted(
        scores,
        key=lambda cid: (
            -scores[cid], cid
        )
    )

    return ranked[:CANDIDATE_K]


# -----------------------------------------
# 3. BASELINE AND IMPROVED RETRIEVER
# -----------------------------------------

class Retriever:

    def __init__(self):

        rows = collection.get(
            include=[
                "documents",
                "metadatas"
            ]
        )

        self.documents = {}

        for cid, text, metadata in zip(
            rows["ids"],
            rows["documents"],
            rows["metadatas"]
        ):

            self.documents[cid] = {
                "text": text,
                "source": metadata["source"],
                "department": metadata["department"],
                "section": metadata["section"]
            }

        if len(self.documents) != 24:

            raise RuntimeError(
                "Expected 24 Day 12 chunks. "
                "Run policy_rag.py --ingest."
            )

        self.ids = sorted(self.documents)

        # Improvement 1: BM25

        self.bm25 = BM25Okapi([
            tokenize(
                self.documents[cid]["text"]
            )
            for cid in self.ids
        ])

        # Improvement 2: Cross-encoder

        print("Loading cross-encoder...")

        self.reranker = CrossEncoder(
            RERANKER_MODEL,
            device="cpu"
        )

        print("Indexed chunks:", len(self.ids))
        print("Retriever initialized.")

    def retrieve(self, query, mode):

        query_vector = embed([query])

        embedding_stats = dict(LAST_STATS)

        # Baseline retrieves four vector results.
        # V2 obtains cosine scores for every chunk
        # to apply the same relevance threshold.

        n_results = (
            TOP_K if mode == "v1"
            else len(self.ids)
        )

        raw = collection.query(
            query_embeddings=query_vector,
            n_results=n_results,
            include=["distances"]
        )

        ranked_ids = raw["ids"][0]

        cosine_scores = {
            cid: 1 - float(distance)
            for cid, distance in zip(
                ranked_ids,
                raw["distances"][0]
            )
        }

        candidate_details = {}

        # ---------------------------------
        # RAG V2: HYBRID + RERANKING
        # ---------------------------------

        if mode == "v2":

            bm25_scores = self.bm25.get_scores(
                tokenize(query)
            )

            lexical_order = sorted(
                range(len(self.ids)),
                key=lambda i: (
                    -float(bm25_scores[i]),
                    self.ids[i]
                )
            )

            lexical_ids = [
                self.ids[i]
                for i in lexical_order
                if bm25_scores[i] > 0
            ][:CANDIDATE_K]

            vector_ids = ranked_ids[:CANDIDATE_K]

            fused_ids = reciprocal_rank_fusion([
                lexical_ids,
                vector_ids
            ])

            pairs = [
                (
                    query,
                    self.documents[cid]["text"]
                )
                for cid in fused_ids
            ]

            reranker_scores = np.asarray(
                self.reranker.predict(
                    pairs,
                    show_progress_bar=False
                )
            ).reshape(-1)

            if (
                len(reranker_scores) != len(fused_ids)
                or not np.isfinite(
                    reranker_scores
                ).all()
            ):

                raise ValueError(
                    "Invalid reranker scores."
                )

            score_map = dict(zip(
                fused_ids,
                map(float, reranker_scores)
            ))

            ranked_ids = sorted(
                fused_ids,
                key=lambda cid: -score_map[cid]
            )[:TOP_K]

            candidate_details = {
                "bm25_ids": lexical_ids,
                "vector_candidate_ids": vector_ids,
                "fused_ids": fused_ids,
                "reranker_scores": score_map
            }

        # Both versions use the same threshold.

        retrieved = []

        for rank, cid in enumerate(
            ranked_ids, start=1
        ):

            similarity = cosine_scores[cid]

            retrieved.append({
                "reference": f"S{rank}",
                "chunk_id": cid,
                **self.documents[cid],
                "similarity": similarity,
                "accepted": (
                    similarity >= RELEVANCE_THRESHOLD
                )
            })

        return (
            retrieved,
            candidate_details,
            embedding_stats
        )


# -----------------------------------------
# 4. COST CALCULATION
# -----------------------------------------

def calculate_cost(input_tokens, output_tokens):

    if (
        input_tokens is None
        or output_tokens is None
        or LLM_MODEL not in RATES
    ):

        return None

    input_rate, output_rate = RATES[LLM_MODEL]

    return (
        input_tokens * input_rate
        + output_tokens * output_rate
    ) / 1_000_000


# -----------------------------------------
# 5. CITED ANSWER GENERATION
# -----------------------------------------

def answer_question(retriever, query, mode):

    start = time.perf_counter()

    retrieved, candidates, embedding_stats = (
        retriever.retrieve(query, mode)
    )

    context = [
        chunk for chunk in retrieved
        if chunk["accepted"]
    ]

    retrieval_seconds = (
        time.perf_counter() - start
    )

    result = {
        "mode": mode,
        "query": query,
        "status": "below_threshold",
        "answer": FALLBACK,
        "retrieved_chunks": retrieved,
        "candidate_details": candidates,
        "cited_sources": [],
        "citation_references_valid": None,
        "generation_called": False,
        "input_tokens": 0,
        "output_tokens": 0,
        "generation_seconds": 0.0,
        "embedding_stats": embedding_stats
    }

    if context:

        generation_start = time.perf_counter()

        response = client.models.generate_content(
            model=LLM_MODEL,

            contents=json.dumps({
                "question": query,
                "context": context
            }),

            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0,
                response_mime_type="application/json",
                response_schema=PolicyAnswer
            )
        )

        result["generation_seconds"] = (
            time.perf_counter() - generation_start
        )

        result["generation_called"] = True

        # Capture actual reported token usage.

        usage = getattr(
            response,
            "usage_metadata",
            None
        )

        result["input_tokens"] = getattr(
            usage,
            "prompt_token_count",
            None
        )

        output_tokens = getattr(
            usage,
            "candidates_token_count",
            None
        )

        thinking_tokens = getattr(
            usage,
            "thoughts_token_count",
            None
        ) or 0

        result["output_tokens"] = (
            output_tokens + thinking_tokens
            if output_tokens is not None
            else None
        )

        try:

            generated = (
                PolicyAnswer.model_validate_json(
                    response.text
                )
            )

        except (ValueError, TypeError):

            result["status"] = "invalid_model_output"

        else:

            reference_map = {
                chunk["reference"]: chunk
                for chunk in context
            }

            valid = all(
                ref in reference_map
                for ref in generated.citations
            )

            result["citation_references_valid"] = valid

            if not generated.answerable:

                result["status"] = "insufficient_context"

                result["model_citations_on_refusal"] = (
                    generated.citations
                )

            elif (
                not valid
                or not generated.citations
                or not generated.answer.strip()
            ):

                result["status"] = (
                    "citation_validation_failed"
                )

            else:

                cited_sources = [
                    reference_map[ref]
                    for ref in dict.fromkeys(
                        generated.citations
                    )
                ]

                result.update({
                    "status": "answered",
                    "answer": generated.answer,
                    "cited_sources": cited_sources
                })

    result["retrieval_seconds"] = retrieval_seconds

    result["latency_seconds"] = (
        time.perf_counter() - start
    )

    result["estimated_cost_usd"] = calculate_cost(
        result["input_tokens"],
        result["output_tokens"]
    ) if result["generation_called"] else 0.0

    return result


# -----------------------------------------
# 6. RETRIEVAL METRICS
# -----------------------------------------

def retrieval_metrics(ranked_ids, relevant_ids, k):

    rank = next(
        (
            i for i, cid in enumerate(
                ranked_ids[:k], start=1
            )
            if cid in relevant_ids
        ),
        0
    )

    return {
        "hit": int(rank > 0),
        "reciprocal_rank": (
            1 / rank if rank else 0
        )
    }


# -----------------------------------------
# 7. ANSWER AND CITATION EVALUATION
# -----------------------------------------

def evaluate(label, result):

    relevant_ids = (
        {
            chunk_id(
                label["source"],
                label["section"]
            )
        }
        if label["source"]
        else set()
    )

    retrieved_ids = [
        chunk["chunk_id"]
        for chunk in result["retrieved_chunks"]
    ]

    accepted_ids = {
        chunk["chunk_id"]
        for chunk in result["retrieved_chunks"]
        if chunk["accepted"]
    }

    cited_ids = {
        chunk["chunk_id"]
        for chunk in result["cited_sources"]
    }

    result["question_id"] = label["id"]

    result["answerable"] = bool(relevant_ids)

    result["relevant_ids"] = sorted(relevant_ids)

    result["expected_fact_patterns"] = label["facts"]

    if relevant_ids:

        result["metrics_at_3"] = retrieval_metrics(
            retrieved_ids,
            relevant_ids,
            3
        )

        result["metrics_at_4"] = retrieval_metrics(
            retrieved_ids,
            relevant_ids,
            4
        )

        result["accepted_hit"] = bool(
            relevant_ids.intersection(
                accepted_ids
            )
        )

        fact_match = (
            result["status"] == "answered"
            and all(
                re.search(
                    pattern,
                    result["answer"],
                    re.IGNORECASE | re.DOTALL
                )
                for pattern in label["facts"]
            )
        )

        citation_match = (
            result["status"] == "answered"
            and relevant_ids.issubset(cited_ids)
            and result["citation_references_valid"]
            is True
        )

        result["fact_match"] = fact_match

        result["citation_match"] = citation_match

        result["test_passed"] = (
            fact_match and citation_match
        )

    else:

        correct_refusal = (
            result["status"] in [
                "below_threshold",
                "insufficient_context"
            ]
            and not cited_ids
            and not result.get(
                "model_citations_on_refusal"
            )
            and result["answer"].startswith(
                "I don't know"
            )
        )

        result["correct_refusal"] = correct_refusal

        result["test_passed"] = correct_refusal

    return result


# -----------------------------------------
# 8. AGGREGATE EVALUATION METRICS
# -----------------------------------------

def summarize(results):

    answerable = [
        r for r in results
        if r["answerable"]
    ]

    unanswerable = [
        r for r in results
        if not r["answerable"]
    ]

    latencies = [
        r["latency_seconds"]
        for r in results
    ]

    def sum_known(field):

        values = [
            r[field] for r in results
        ]

        if any(v is None for v in values):

            return None

        return sum(values)

    total_cost = sum_known(
        "estimated_cost_usd"
    )

    return {
        "total_questions": len(results),

        "answerable_questions": len(answerable),

        "unanswerable_questions": len(unanswerable),

        "hit_rate_at_3": mean([
            r["metrics_at_3"]["hit"]
            for r in answerable
        ]),

        "mrr_at_3": mean([
            r["metrics_at_3"]["reciprocal_rank"]
            for r in answerable
        ]),

        "hit_rate_at_4": mean([
            r["metrics_at_4"]["hit"]
            for r in answerable
        ]),

        "mrr_at_4": mean([
            r["metrics_at_4"]["reciprocal_rank"]
            for r in answerable
        ]),

        "accepted_context_hit_rate": mean([
            r["accepted_hit"]
            for r in answerable
        ]),

        "answer_fact_match_rate": mean([
            r["fact_match"]
            for r in answerable
        ]),

        "citation_match_rate": mean([
            r["citation_match"]
            for r in answerable
        ]),

        "answerable_pass_rate": mean([
            r["test_passed"]
            for r in answerable
        ]),

        "refusal_accuracy": mean([
            r["correct_refusal"]
            for r in unanswerable
        ]),

        "unsupported_answers": sum(
            r["status"] == "answered"
            for r in unanswerable
        ),

        "incorrect_refusals": sum(
            r["status"] in [
                "below_threshold",
                "insufficient_context"
            ]
            for r in answerable
        ),

        "citation_validation_failures": sum(
            r["status"] == "citation_validation_failed"
            for r in results
        ),

        "invalid_model_outputs": sum(
            r["status"] == "invalid_model_output"
            for r in results
        ),

        "passed_tests": sum(
            r["test_passed"]
            for r in results
        ),

        "overall_pass_rate": mean([
            r["test_passed"]
            for r in results
        ]),

        "average_retrieval_seconds": mean([
            r["retrieval_seconds"]
            for r in results
        ]),

        "average_generation_seconds": mean([
            r["generation_seconds"]
            for r in results
        ]),

        "average_latency_seconds": mean(latencies),

        "p95_latency_seconds": round(
            float(np.percentile(latencies, 95)),
            6
        ),

        "generation_calls": sum(
            r["generation_called"]
            for r in results
        ),

        "generation_calls_avoided": sum(
            not r["generation_called"]
            for r in results
        ),

        "embedding_api_calls": sum(
            r["embedding_stats"].get("api_calls", 0)
            for r in results
        ),

        "input_tokens": sum_known(
            "input_tokens"
        ),

        "output_tokens_including_thinking": sum_known(
            "output_tokens"
        ),

        "estimated_generation_cost_usd": (
            round(total_cost, 8)
            if total_cost is not None
            else None
        )
    }


# -----------------------------------------
# 9. FULL BASELINE VS V2 EXPERIMENT
# -----------------------------------------

def run_evaluation(retriever):

    labels = json.loads(
        DATA.read_text(encoding="utf-8-sig")
    )

    if (
        len(labels) != 30
        or len({q["id"] for q in labels}) != 30
        or len({q["query"] for q in labels}) != 30
        or sum(bool(q["source"]) for q in labels) != 24
    ):

        raise ValueError(
            "Expected 30 unique questions: "
            "24 answerable and 6 unanswerable."
        )

    for label in labels:

        if label["source"]:

            expected_id = chunk_id(
                label["source"],
                label["section"]
            )

            if expected_id not in retriever.documents:

                raise RuntimeError(
                    f"Missing chunk for Q{label['id']}"
                )

        for pattern in label["facts"]:

            re.compile(pattern)

    configuration = {
        "embedding_model": MODEL,
        "generation_model": LLM_MODEL,
        "reranker_model": RERANKER_MODEL,
        "top_k": TOP_K,
        "candidate_k": CANDIDATE_K,
        "rrf_k": RRF_K,
        "threshold": RELEVANCE_THRESHOLD,
        "assumed_generation_rates": RATES.get(
            LLM_MODEL
        ),
        "cost_scope": (
            "Estimated generation cost only. "
            "Shared embedding prewarm excluded."
        )
    }

    # Prevent mixing incompatible experiments.

    signature = hashlib.sha256(
        json.dumps(
            [
                labels,
                retriever.documents,
                configuration,
                SYSTEM_PROMPT
            ],
            sort_keys=True
        ).encode()
        + Path(__file__).read_bytes()
    ).hexdigest()

    # Resume an interrupted evaluation.

    if CHECKPOINT.exists():

        saved = json.loads(
            CHECKPOINT.read_text(
                encoding="utf-8"
            )
        )

        if saved["signature"] != signature:

            raise RuntimeError(
                "Checkpoint differs from current "
                "code, labels or configuration. "
                "Archive the checkpoint before "
                "starting a fresh run."
            )

        print(
            "Resuming completed evaluations:",
            len(saved["results"])
        )

    else:

        saved = {
            "signature": signature,
            "results": {},
            "prewarm_stats": None
        }

    # Prewarm query embeddings for both versions.

    if saved["prewarm_stats"] is None:

        print("Prewarming query embeddings...")

        embed([
            label["query"]
            for label in labels
        ])

        saved["prewarm_stats"] = dict(
            LAST_STATS
        )

        save_json(CHECKPOINT, saved)

    # Execute both versions for all questions.
    # Alternate the order to reduce timing bias.

    for label in labels:

        order = (
            MODES if label["id"] % 2
            else MODES[::-1]
        )

        for mode in order:

            key = f"{label['id']}:{mode}"

            if key in saved["results"]:

                continue

            print("\n" + "=" * 60)

            print(
                "Question:",
                label["id"],
                "| Version:",
                mode
            )

            print(label["query"])

            try:

                result = answer_question(
                    retriever,
                    label["query"],
                    mode
                )

                result = evaluate(
                    label,
                    result
                )

            except Exception as error:

                print("Evaluation paused:", error)

                print(
                    "Completed results are preserved. "
                    "Resolve the error and rerun."
                )

                raise

            saved["results"][key] = result

            save_json(CHECKPOINT, saved)

            print("Status:", result["status"])
            print("Answer:", result["answer"])
            print("Passed:", result["test_passed"])

            print(
                "Latency:",
                round(result["latency_seconds"], 4)
            )

    # -------------------------------------
    # 10. COMPARE BOTH VERSIONS
    # -------------------------------------

    results_by_mode = {
        mode: [
            saved["results"][
                f"{label['id']}:{mode}"
            ]
            for label in labels
        ]
        for mode in MODES
    }

    summary = {
        mode: summarize(
            results_by_mode[mode]
        )
        for mode in MODES
    }

    differences = {}

    for key, value in summary["v1"].items():

        v2_value = summary["v2"][key]

        if (
            isinstance(value, (int, float))
            and isinstance(v2_value, (int, float))
        ):

            differences[key] = round(
                v2_value - value,
                8
            )

    answer_changes = {
        "improved": [],
        "worsened": [],
        "unchanged": []
    }

    retrieval_changes = {
        "improved": [],
        "worsened": [],
        "unchanged": []
    }

    for v1, v2 in zip(
        results_by_mode["v1"],
        results_by_mode["v2"]
    ):

        difference = (
            int(v2["test_passed"])
            - int(v1["test_passed"])
        )

        category = (
            "improved" if difference > 0
            else "worsened" if difference < 0
            else "unchanged"
        )

        answer_changes[category].append(
            v1["question_id"]
        )

        if v1["answerable"]:

            rank_difference = (
                v2["metrics_at_4"]["reciprocal_rank"]
                - v1["metrics_at_4"]["reciprocal_rank"]
            )

            category = (
                "improved" if rank_difference > 0
                else "worsened" if rank_difference < 0
                else "unchanged"
            )

            retrieval_changes[category].append(
                v1["question_id"]
            )

    report = {
        "configuration": configuration,

        "shared_embedding_prewarm_stats": (
            saved["prewarm_stats"]
        ),

        "summary": summary,

        "delta_v2_minus_v1": differences,

        "answer_changes": answer_changes,

        "retrieval_rank_changes": retrieval_changes,

        "results": results_by_mode
    }

    save_json(REPORT, report)

    # -------------------------------------
    # 11. GENERATE HUMAN-READABLE TEST LOG
    # -------------------------------------

    lines = [
        "AI05 Activity 05 - RAG V1 VS V2",
        "",
        json.dumps(summary, indent=4)
    ]

    for v1, v2 in zip(
        results_by_mode["v1"],
        results_by_mode["v2"]
    ):

        lines.append(
            f"\nQ{v1['question_id']}: {v1['query']}"
        )

        for result in (v1, v2):

            lines.append(
                f"{result['mode']} | "
                f"{result['status']} | "
                f"Passed: {result['test_passed']}"
            )

            lines.append(
                f"Answer: {result['answer']}"
            )

            for source in result["cited_sources"]:

                lines.append(
                    f"Citation: {source['source']} | "
                    f"{source['section']} | "
                    f"{source['chunk_id']}"
                )

            lines.append(
                f"Latency: "
                f"{result['latency_seconds']:.4f}s"
            )

        lines.append("-" * 60)

    LOG.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print("\n===== FINAL RAG V1 VS V2 SUMMARY =====")

    print(json.dumps(
        summary,
        indent=4
    ))

    print("\n===== V2 MINUS V1 =====")

    print(json.dumps(
        differences,
        indent=4
    ))

    print("\n===== ANSWER CHANGES =====")

    print(json.dumps(
        answer_changes,
        indent=4
    ))

    print("\n===== RETRIEVAL RANK CHANGES =====")

    print(json.dumps(
        retrieval_changes,
        indent=4
    ))

    print("\nReport saved:", REPORT)
    print("Test log saved:", LOG)


# -----------------------------------------
# 12. LIVE DEMONSTRATION
# -----------------------------------------

def run_demo(retriever, query, selected_mode):

    modes = (
        MODES if selected_mode == "both"
        else (selected_mode,)
    )

    for mode in modes:

        result = answer_question(
            retriever,
            query,
            mode
        )

        print("\n" + "=" * 60)
        print("RAG VERSION:", mode)
        print("Question:", query)
        print("Answer:", result["answer"])
        print("Status:", result["status"])

        print("\nRetrieved chunks:")

        for chunk in result["retrieved_chunks"]:

            print(
                chunk["source"],
                chunk["section"],
                round(chunk["similarity"], 4),
                "ACCEPTED"
                if chunk["accepted"]
                else "REJECTED"
            )

        print("\nCitations:")

        for source in result["cited_sources"]:

            print(
                source["source"],
                source["section"],
                source["chunk_id"]
            )

        print(
            "\nLatency:",
            round(result["latency_seconds"], 4)
        )

        print(
            "Estimated generation cost:",
            result["estimated_cost_usd"]
        )


# -----------------------------------------
# 13. COMMAND-LINE INTERFACE
# -----------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--eval",
        action="store_true"
    )

    parser.add_argument(
        "--demo",
        type=str
    )

    parser.add_argument(
        "--mode",
        choices=["v1", "v2", "both"],
        default="both"
    )

    args = parser.parse_args()

    if not args.eval and not args.demo:

        parser.print_help()

        return

    retriever = Retriever()

    if args.eval:

        run_evaluation(retriever)

    if args.demo:

        run_demo(
            retriever,
            args.demo,
            args.mode
        )


if __name__ == "__main__":
    main()
