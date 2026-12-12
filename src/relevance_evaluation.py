
import json
from pathlib import Path

from rag import answer, RELEVANCE_THRESHOLD

ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "outputs"
OUTPUT.mkdir(exist_ok=True)

TEST_CASES = [
    "How many days of annual leave do employees get?",
    "What is the boiling point of pure water at sea level?"
]


def main():

    results = []

    print("\n===== RELEVANCE THRESHOLD EVALUATION =====")
    print("Threshold:", RELEVANCE_THRESHOLD)

    for index, question in enumerate(TEST_CASES, start=1):

        print("\n" + "=" * 60)
        print("TEST CASE:", index)
        print("Question:", question)

        result = answer(question)

        passed = (
            result["status"] == "below_threshold"
            and result.get("generation_called") is False
            and not result["cited_sources"]
        )

        results.append({
            "question": question,
            "answer": result["answer"],
            "expected_status": "below_threshold",
            "actual_status": result["status"],
            "generation_called": result.get("generation_called"),
            "test_passed": passed
        })

        print("Test:", "PASSED" if passed else "FAILED")

    passed_tests = sum(
        r["test_passed"] for r in results
    )

    avoided_calls = sum(
        r["generation_called"] is False
        for r in results
    )

    summary = {
        "threshold": RELEVANCE_THRESHOLD,
        "total_tests": len(results),
        "passed_tests": passed_tests,
        "failed_tests": len(results) - passed_tests,
        "generation_api_calls_avoided": avoided_calls,
        "pass_rate": passed_tests / len(results)
    }

    report = {
        "summary": summary,
        "results": results
    }

    output_file = (
        OUTPUT / "activity_07_relevance_report.json"
    )

    output_file.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\n===== FINAL EVALUATION SUMMARY =====")

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nRelevance evaluation report saved successfully!")


if __name__ == "__main__":
    main()
