
import json
import re
import time

from pathlib import Path

from dotenv import load_dotenv
from langfuse import get_client
from google.genai import types
from pydantic import ValidationError

from policy_rag import (
    retrieve,
    client,
    LLM_MODEL,
    SYSTEM_PROMPT,
    PolicyAnswer,
    FALLBACK
)

from embedding_service import LAST_STATS
from embedding_similarity import MODEL


ROOT = Path(__file__).resolve().parents[1]

load_dotenv(ROOT / ".env")

OUTPUT = ROOT / "outputs"
OUTPUT.mkdir(exist_ok=True)

langfuse = get_client()


# 1. FIVE EVALUATION QUERIES

TEST_CASES = [
    {
        "query": "How many days of paid annual leave do employees receive per year?",
        "source": "annual_leave.md",
        "pattern": r"\b(18|eighteen)\s+days\b"
    },
    {
        "query": "How many days per week may employees work remotely?",
        "source": "remote_work.md",
        "pattern": r"\b(2|two)\s+days\b"
    },
    {
        "query": "What is the deadline for submitting expense claims?",
        "source": "expense_reimbursement.md",
        "pattern": r"\b(30|thirty)\s+days\b"
    },
    {
        "query": "What is the minimum employee password length?",
        "source": "password_security.md",
        "pattern": r"\b(12|twelve)\s+characters?\b"
    },
    {
        "query": "How frequently must critical company data be backed up?",
        "source": "data_backup.md",
        "pattern": r"daily|every day|once a day"
    }
]


# 2. TOKEN USAGE AND COST ESTIMATION

def measure_usage(response):

    usage = response.usage_metadata

    if usage is None:
        return None, None

    input_tokens = usage.prompt_token_count
    output_tokens = usage.candidates_token_count

    if input_tokens is None or output_tokens is None:
        return None, None

    thinking_tokens = usage.thoughts_token_count or 0

    output_tokens += thinking_tokens

    token_usage = {
        "input": input_tokens,
        "output": output_tokens,
        "total": input_tokens + output_tokens
    }

    # Standard paid-tier estimate.
    # Does not represent the actual free-tier bill.

    costs = None

    if LLM_MODEL == "gemini-3.1-flash-lite":

        input_cost = input_tokens * 0.25 / 1_000_000

        output_cost = output_tokens * 1.50 / 1_000_000

        costs = {
            "input": input_cost,
            "output": output_cost,
            "total": input_cost + output_cost
        }

    return token_usage, costs


# 3. INSTRUMENT ONE RAG REQUEST

def traced_rag(test):

    query = test["query"]

    started = time.perf_counter()

    timings = {}

    token_usage = None
    costs = None

    answer = FALLBACK
    cited_sources = []
    status = "insufficient_context"

    with langfuse.start_as_current_observation(
        name="ai09-rag-request",
        as_type="span",
        input={"query": query}
    ) as root:

        trace_id = langfuse.get_current_trace_id()

        # SPAN 1: DOCUMENT RETRIEVAL

        with langfuse.start_as_current_observation(
            name="document-retrieval",
            as_type="span",
            input=query
        ) as span:

            start = time.perf_counter()

            retrieved = retrieve(query, k=4)

            timings["document-retrieval"] = (
                time.perf_counter() - start
            )

            span.update(
                output=retrieved,
                metadata={
                    "database": "ChromaDB",
                    "embedding_model": MODEL,
                    "top_k": 4,
                    "embedding_stats": dict(LAST_STATS),
                    "latency_seconds":
                        timings["document-retrieval"]
                }
            )

        # SPAN 2: CONTEXT PREPARATION

        with langfuse.start_as_current_observation(
            name="context-preparation",
            as_type="span"
        ) as span:

            start = time.perf_counter()

            accepted = [
                chunk for chunk in retrieved
                if chunk["accepted"]
            ]

            context = [
                {
                    "reference": chunk["reference"],
                    "source": chunk["source"],
                    "text": chunk["text"]
                }
                for chunk in accepted
            ]

            prompt = json.dumps({
                "question": query,
                "context": context
            })

            timings["context-preparation"] = (
                time.perf_counter() - start
            )

            span.update(
                output={
                    "accepted_chunks": len(accepted),
                    "context": context
                }
            )

        raw_answer = ""

        # SPAN 3: LLM GENERATION

        if accepted:

            with langfuse.start_as_current_observation(
                name="gemini-generation",
                as_type="generation",
                model=LLM_MODEL,
                model_parameters={"temperature": 0},
                input={
                    "system_prompt": SYSTEM_PROMPT,
                    "user_prompt": prompt
                }
            ) as generation:

                start = time.perf_counter()

                response = client.models.generate_content(
                    model=LLM_MODEL,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        temperature=0,
                        response_mime_type="application/json",
                        response_schema=PolicyAnswer
                    )
                )

                timings["gemini-generation"] = (
                    time.perf_counter() - start
                )

                raw_answer = response.text or ""

                token_usage, costs = measure_usage(
                    response
                )

                update = {
                    "output": raw_answer,
                    "metadata": {
                        "latency_seconds":
                            timings["gemini-generation"],
                        "cost_basis":
                            "Standard paid-tier estimate"
                    }
                }

                if token_usage is not None:
                    update["usage_details"] = token_usage

                if costs is not None:
                    update["cost_details"] = costs

                generation.update(**update)

        # SPAN 4: OUTPUT VALIDATION

        with langfuse.start_as_current_observation(
            name="output-validation",
            as_type="span"
        ) as span:

            start = time.perf_counter()

            if accepted:

                try:

                    parsed = PolicyAnswer.model_validate_json(
                        raw_answer
                    )

                    source_map = {
                        chunk["reference"]: chunk
                        for chunk in accepted
                    }

                    if not parsed.answerable:

                        status = "insufficient_context"

                    elif (
                        parsed.answer.strip()
                        and parsed.citations
                        and all(
                            ref in source_map
                            for ref in parsed.citations
                        )
                    ):

                        answer = parsed.answer

                        cited_sources = [
                            source_map[ref]
                            for ref in parsed.citations
                        ]

                        status = "answered"

                    else:

                        status = "invalid_citation_or_answer"

                except ValidationError:

                    status = "invalid_model_output"

            fact_correct = bool(
                re.search(
                    test["pattern"],
                    answer,
                    re.IGNORECASE
                )
            )

            citation_correct = any(
                source["source"] == test["source"]
                and source["section"] == "Policy"
                for source in cited_sources
            )

            passed = (
                status == "answered"
                and fact_correct
                and citation_correct
            )

            timings["output-validation"] = (
                time.perf_counter() - start
            )

            span.update(
                output={
                    "status": status,
                    "fact_correct": fact_correct,
                    "citation_correct": citation_correct,
                    "passed": passed
                }
            )

        # ADD EVALUATION SCORE TO TRACE

        langfuse.score_current_trace(
            name="policy-answer-check",
            value=float(passed),
            data_type="NUMERIC",
            comment=(
                "Expected fact and citation matched."
                if passed
                else "Expected fact or citation missing."
            )
        )

        total_latency = time.perf_counter() - started

        result = {
            "trace_id": trace_id,
            "query": query,
            "answer": answer,
            "status": status,
            "model": LLM_MODEL,
            "citations": [
                {
                    "source": source["source"],
                    "chunk_id": source["chunk_id"]
                }
                for source in cited_sources
            ],
            "span_latency_seconds": timings,
            "total_latency_seconds": total_latency,
            "token_usage": token_usage,
            "estimated_generation_cost_usd": (
                costs["total"] if costs else None
            ),
            "passed": passed
        }

        root.update(output=result)

    return result


# 4. EXECUTE FIVE QUERIES

def main():

    if not langfuse.auth_check():

        raise RuntimeError(
            "Langfuse authentication failed. "
            "Check your .env configuration."
        )

    print("Langfuse connection successful.")

    results = []
    errors = []

    try:

        for index, test in enumerate(
            TEST_CASES, start=1
        ):

            print(f"\n===== QUERY {index} =====")

            try:

                result = traced_rag(test)

                results.append(result)

                print(json.dumps(result, indent=4))

            except Exception as error:

                errors.append({
                    "query": test["query"],
                    "error_type": type(error).__name__
                })

                print("Query failed:", type(error).__name__)

    finally:

        langfuse.flush()

    # 5. IDENTIFY THE SLOWEST SPAN

    spans = [
        {
            "query": result["query"],
            "trace_id": result["trace_id"],
            "span": name,
            "latency_seconds": duration
        }
        for result in results
        for name, duration in
        result["span_latency_seconds"].items()
    ]

    slowest = max(
        spans,
        key=lambda x: x["latency_seconds"],
        default=None
    )

    # 6. IDENTIFY MOST EXPENSIVE GENERATION

    costed_results = [
        result for result in results
        if result["estimated_generation_cost_usd"]
        is not None
    ]

    expensive = max(
        costed_results,
        key=lambda x:
            x["estimated_generation_cost_usd"],
        default=None
    )

    summary = {
        "total_queries": len(TEST_CASES),
        "completed_queries": len(results),
        "execution_errors": len(errors),
        "passed": sum(r["passed"] for r in results),
        "failed": len(TEST_CASES) - sum(
            r["passed"] for r in results
        ),
        "average_latency_seconds": (
            sum(
                r["total_latency_seconds"]
                for r in results
            ) / len(results)
            if results else None
        ),
        "slowest_span": slowest,
        "most_expensive_call": (
            {
                "query": expensive["query"],
                "trace_id": expensive["trace_id"],
                "cost_usd":
                    expensive["estimated_generation_cost_usd"]
            }
            if expensive else None
        ),
        "total_estimated_generation_cost_usd": (
            sum(
                r["estimated_generation_cost_usd"]
                for r in costed_results
            )
            if costed_results else None
        )
    }

    report = {
        "summary": summary,
        "results": results,
        "errors": errors,
        "cost_scope": (
            "Standard paid-tier generation estimate. "
            "Excludes embedding charges and cache discounts."
        )
    }

    path = (
        OUTPUT /
        "ai09_activity_02_langfuse_report.json"
    )

    path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\n===== LANGFUSE OBSERVABILITY SUMMARY =====")

    print(json.dumps(summary, indent=4))

    print("\nReport saved:", path)


if __name__ == "__main__":
    main()

