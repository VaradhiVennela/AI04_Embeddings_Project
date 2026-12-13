
import json
import re
from pathlib import Path

from policy_rag import answer, RELEVANCE_THRESHOLD


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs"
OUTPUT.mkdir(exist_ok=True)


# 12 answerable questions

TEST_CASES = [
    (
        "How many days of paid annual leave do employees receive per year?",
        "annual_leave.md",
        r"\b18\b"
    ),
    (
        "How many days of paid sick leave do employees receive per year?",
        "sick_leave.md",
        r"\b10\b"
    ),
    (
        "How many days per week may employees work remotely?",
        "remote_work.md",
        r"\b(2|two)\b"
    ),
    (
        "What are the standard working hours?",
        "working_hours.md",
        r"9(?::00)?\s*a\.?m\.?.*6(?::00)?\s*p\.?m\.?"
    ),
    (
        "What is the deadline for submitting expense claims?",
        "expense_reimbursement.md",
        r"\b30\b"
    ),
    (
        "Within how many days must new employees complete onboarding training?",
        "employee_onboarding.md",
        r"\b14\b"
    ),
    (
        "What is the minimum employee password length?",
        "password_security.md",
        r"\b12\b"
    ),
    (
        "Is multi-factor authentication mandatory for employee accounts?",
        "multi_factor_authentication.md",
        r"\b(mandatory|required|yes)\b"
    ),
    (
        "Within how much time must security incidents be reported?",
        "incident_reporting.md",
        r"\b(1|one|an)\s+hour\b|\b60\s+minutes\b"
    ),

    # Corrected Test Case 10

    (
        "What software may employees install on company devices?",
        "software_installation.md",
        r"\b(?:IT[- ]approved|approved by (?:the )?IT(?: department)?)\b"
    ),
    (
        "How frequently must critical company data be backed up?",
        "data_backup.md",
        r"\b(daily|every day|once a day)\b"
    ),
    (
        "After how many minutes of inactivity must company laptops automatically lock?",
        "device_security.md",
        r"\b(5|five)\b"
    ),

    # 3 unanswerable questions

    (
        "What is the boiling point of pure water at sea level?",
        None,
        None
    ),
    (
        "What is the salary band for senior software engineers?",
        None,
        None
    ),
    (
        "How many days of maternity leave do employees receive?",
        None,
        None
    )
]


def main():

    results = []
    logs = []

    print("\n===== POLICY RAG SMOKE TEST =====")
    print("Total questions:", len(TEST_CASES))
    print("Threshold:", RELEVANCE_THRESHOLD)

    for index, test in enumerate(
        TEST_CASES, start=1
    ):

        query, expected_source, pattern = test

        print("\n" + "=" * 60)
        print("TEST CASE:", index)

        try:

            result = answer(query)

            sources = [
                source["source"]
                for source in result["cited_sources"]
            ]

            if expected_source is not None:

                passed = (
                    result["status"] == "answered"
                    and expected_source in sources
                    and result["citation_references_valid"]
                    is True
                    and bool(re.search(
                        pattern,
                        result["answer"],
                        re.IGNORECASE | re.DOTALL
                    ))
                )

            else:

                passed = (
                    result["status"] in [
                        "below_threshold",
                        "insufficient_context"
                    ]
                    and not sources
                    and result["answer"].startswith(
                        "I don't know"
                    )
                )

        except Exception as error:

            result = {
                "query": query,
                "status": "execution_error",
                "answer": "",
                "error": str(error),
                "cited_sources": [],
                "retrieved_chunks": [],
                "generation_called": None
            }

            passed = False

        result["test_id"] = index
        result["expected_source"] = expected_source
        result["expected_pattern"] = pattern

        result["expected_status"] = (
            "answered" if expected_source
            else "refused"
        )

        result["test_passed"] = passed

        results.append(result)

        status = "PASSED" if passed else "FAILED"

        log = (
            f"Test {index}: {status}\n"
            f"Question: {query}\n"
            f"Expected: {result['expected_status']}\n"
            f"Actual: {result['status']}\n"
            f"Answer: {result['answer']}\n"
            f"Error: {result.get('error', 'None')}\n"
            + "\n".join(
                f"{chunk['source']} | "
                f"{chunk['section']} | "
                f"Score: {chunk['similarity']:.4f}"
                for chunk in result["retrieved_chunks"]
            )
            + "\n" + "-" * 60
        )

        logs.append(log)

        print("Test:", status)

    # -------------------------------------
    # EVALUATION METRICS
    # -------------------------------------

    passed_tests = sum(
        result["test_passed"]
        for result in results
    )

    answerable_passed = sum(
        result["test_passed"]
        for result in results
        if result["expected_source"] is not None
    )

    unanswerable_passed = sum(
        result["test_passed"]
        for result in results
        if result["expected_source"] is None
    )

    latencies = [
        result["execution_seconds"]
        for result in results
        if "execution_seconds" in result
    ]

    summary = {
        "threshold": RELEVANCE_THRESHOLD,
        "total_tests": len(results),
        "passed_tests": passed_tests,
        "failed_tests": len(results) - passed_tests,
        "answerable_passed": answerable_passed,
        "unanswerable_passed": unanswerable_passed,
        "generation_calls": sum(
            result["generation_called"] is True
            for result in results
        ),
        "generation_calls_avoided": sum(
            result["generation_called"] is False
            for result in results
        ),
        "citation_validation_failures": sum(
            result["status"]
            == "citation_validation_failed"
            for result in results
        ),
        "execution_errors": sum(
            result["status"] == "execution_error"
            for result in results
        ),
        "average_latency_seconds": (
            round(sum(latencies) / len(latencies), 4)
            if latencies else None
        ),
        "pass_rate": round(
            passed_tests / len(results) * 100, 2
        )
    }

    report = {
        "summary": summary,
        "results": results
    }

    json_path = (
        OUTPUT / "activity_08_smoke_test.json"
    )

    json_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    summary_text = (
        "\n===== FINAL SMOKE TEST SUMMARY =====\n"
        + "\n".join(
            f"{key}: {value}"
            for key, value in summary.items()
        )
    )

    log_path = OUTPUT / "activity_08_test_log.txt"

    log_path.write_text(
        "\n\n".join(logs) + "\n" + summary_text,
        encoding="utf-8"
    )

    print(summary_text)
    print("\nJSON report saved:", json_path)
    print("Test log saved:", log_path)


if __name__ == "__main__":
    main()
