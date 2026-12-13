
import json
import inspect

from pathlib import Path
from uuid import uuid4
from unittest.mock import patch

from memory_agent import MemoryAgent


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "outputs"
OUTPUT.mkdir(exist_ok=True)

FACT_1 = "The employee prefers Python."
FACT_2 = "The employee drinks black coffee."


# 1. Define five test cases

TEST_CASES = [
    {
        "input": f"Remember {FACT_1}",
        "expected_tool": "save_fact",
        "expected_args": {"fact": FACT_1},
        "expected_answer": f"Memory saved: {FACT_1}"
    },
    {
        "input": f"Remember {FACT_2}",
        "expected_tool": "save_fact",
        "expected_args": {"fact": FACT_2},
        "expected_answer": f"Memory saved: {FACT_2}"
    },
    {
        "input": f"Recall {FACT_1}",
        "expected_tool": "recall",
        "expected_args": {"query": FACT_1},
        "expected_answer": FACT_1
    },
    {
        "input": "Recall What beverage does the employee drink?",
        "expected_tool": "recall",
        "expected_args": {
            "query": "What beverage does the employee drink?"
        },
        "expected_answer": FACT_2
    },
    {
        "input": "Recall What is the boiling point of water?",
        "expected_tool": "recall",
        "expected_args": {
            "query": "What is the boiling point of water?"
        },
        "expected_answer": "No relevant stored memory found."
    }
]


# 2. Initialize an isolated agent

agent = MemoryAgent(
    namespace=f"ai08_eval_{uuid4().hex}"
)

memory = agent.long_term

actual_calls = []

original_save = memory.save_fact
original_recall = memory.recall


# 3. Capture actual tool calls and arguments

def capture(tool_name, original_function):

    def wrapper(*args, **kwargs):

        arguments = inspect.signature(
            original_function
        ).bind(*args, **kwargs)

        actual_calls.append({
            "tool": tool_name,
            "arguments": dict(arguments.arguments)
        })

        return original_function(*args, **kwargs)

    return wrapper


# 4. Execute and evaluate test cases

results = []

with patch.object(
    memory,
    "save_fact",
    side_effect=capture(
        "save_fact", original_save
    )
), patch.object(
    memory,
    "recall",
    side_effect=capture(
        "recall", original_recall
    )
):

    for index, test in enumerate(
        TEST_CASES, start=1
    ):

        actual_calls.clear()

        response = agent.run(test["input"])

        actual_answer = response["answer"]

        tool_correct = (
            len(actual_calls) == 1
            and actual_calls[0]["tool"]
            == test["expected_tool"]
        )

        arguments_correct = (
            tool_correct
            and actual_calls[0]["arguments"]
            == test["expected_args"]
        )

        answer_correct = (
            actual_answer.strip()
            == test["expected_answer"].strip()
        )

        passed = (
            tool_correct
            and arguments_correct
            and answer_correct
        )

        result = {
            "test_id": index,
            "input": test["input"],
            "expected_tool": test["expected_tool"],
            "expected_args": test["expected_args"],
            "actual_calls": list(actual_calls),
            "expected_answer": test["expected_answer"],
            "actual_answer": actual_answer,
            "tool_correct": tool_correct,
            "arguments_correct": arguments_correct,
            "answer_correct": answer_correct,
            "passed": passed
        }

        results.append(result)

        print(f"\n===== TEST {index} =====")

        print("Input:", test["input"])
        print("Expected tool:", test["expected_tool"])
        print("Actual calls:", actual_calls)

        print(
            "Tool selection:",
            "PASS" if tool_correct else "FAIL"
        )

        print(
            "Arguments:",
            "PASS" if arguments_correct else "FAIL"
        )

        print(
            "Final answer:",
            "PASS" if answer_correct else "FAIL"
        )

        print("Actual answer:", actual_answer)

        print(
            "Overall:",
            "PASS" if passed else "FAIL"
        )


# 5. Calculate accuracy metrics

total = len(results)

summary = {
    "total_tests": total,

    "tool_selection_accuracy": (
        sum(r["tool_correct"] for r in results)
        / total * 100
    ),

    "argument_accuracy": (
        sum(r["arguments_correct"] for r in results)
        / total * 100
    ),

    "answer_accuracy": (
        sum(r["answer_correct"] for r in results)
        / total * 100
    ),

    "passed_tests": sum(
        r["passed"] for r in results
    ),

    "failed_tests": sum(
        not r["passed"] for r in results
    )
}


# 6. Save evaluation report

report = {
    "summary": summary,
    "results": results
}

report_path = (
    OUTPUT /
    "ai08_activity_04_tool_accuracy_report.json"
)

report_path.write_text(
    json.dumps(report, indent=4),
    encoding="utf-8"
)

print("\n===== TOOL ACCURACY SUMMARY =====")

print(json.dumps(summary, indent=4))

print("\nReport saved:", report_path)
