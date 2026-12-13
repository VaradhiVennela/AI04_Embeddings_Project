
import json
import re
import operator

from pathlib import Path
from typing import TypedDict

from langgraph.graph import StateGraph, START, END

from policy_rag import retrieve


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "outputs"
OUTPUT.mkdir(exist_ok=True)


# 1. SHARED AGENT STATE

class AgentState(TypedDict):

    query: str
    pending_workers: list[str]
    next_worker: str
    research_query: str
    math_expression: str
    research_results: list[dict]
    math_result: str
    workers_used: list[str]
    trajectory: list[str]
    final_answer: str


# 2. PLAN THE REQUIRED TASKS

def plan_tasks(state: AgentState):

    query = state["query"]

    parts = re.split(
        r"\bcalculate\b",
        query,
        maxsplit=1,
        flags=re.IGNORECASE
    )

    workers = []
    research_query = parts[0].strip()
    math_expression = ""

    if research_query:

        workers.append("researcher")

    if len(parts) == 2:

        math_expression = parts[1].strip()

        workers.append("math")

    return {
        "pending_workers": workers,
        "research_query": research_query,
        "math_expression": math_expression,
        "trajectory": [
            f"Planned workers: {workers}"
        ]
    }


# 3. SUPERVISOR

def supervisor(state: AgentState):

    pending = state["pending_workers"]

    next_worker = (
        pending[0] if pending else "finish"
    )

    print("Supervisor selected:", next_worker)

    return {
        "next_worker": next_worker,
        "trajectory": state["trajectory"] + [
            f"Supervisor selected: {next_worker}"
        ]
    }


def route_worker(state: AgentState):

    return state["next_worker"]


# 4. RESEARCHER WORKER

def researcher(state: AgentState):

    print("\nResearcher is searching documents...")

    retrieved = retrieve(
        state["research_query"],
        k=4
    )

    accepted = [
        chunk for chunk in retrieved
        if chunk["accepted"]
    ]

    results = [
        {
            "source": chunk["source"],
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"],
            "similarity": chunk["similarity"]
        }
        for chunk in accepted
    ]

    print("Retrieved chunks:", len(results))

    return {
        "research_results": results,
        "pending_workers":
            state["pending_workers"][1:],
        "workers_used":
            state["workers_used"] + ["researcher"],
        "trajectory": state["trajectory"] + [
            f"Researcher retrieved {len(results)} chunks"
        ]
    }


# 5. MATH WORKER

def math_worker(state: AgentState):

    expression = state["math_expression"]

    print("\nMath worker calculating:", expression)

    operations = {
        "+": operator.add,
        "-": operator.sub,
        "*": operator.mul,
        "/": operator.truediv
    }

    match = re.fullmatch(
        r"(-?\d+)\s*([+\-*/])\s*(-?\d+)[.!?]?",
        expression
    )

    if not match:

        result = "Unsupported arithmetic expression."

    else:

        first, symbol, second = match.groups()

        first = int(first)
        second = int(second)

        if symbol == "/" and second == 0:

            result = "Division by zero is not allowed."

        else:

            value = operations[symbol](
                first,
                second
            )

            result = f"{first} {symbol} {second} = {value}"

    print("Math result:", result)

    return {
        "math_result": result,
        "pending_workers":
            state["pending_workers"][1:],
        "workers_used":
            state["workers_used"] + ["math"],
        "trajectory": state["trajectory"] + [
            f"Math worker completed: {result}"
        ]
    }


# 6. COMBINE RESULTS

def combine_results(state: AgentState):

    sections = []

    if "researcher" in state["workers_used"]:

        if state["research_results"]:

            evidence = "\n\n".join(
                f"Source: {item['source']}\n"
                f"{item['text']}"
                for item in state["research_results"]
            )

        else:

            evidence = "No relevant policy evidence found."

        sections.append(
            f"Research findings:\n{evidence}"
        )

    if "math" in state["workers_used"]:

        sections.append(
            f"Calculation: {state['math_result']}"
        )

    answer = (
        "\n\n".join(sections)
        or "No task identified."
    )

    return {
        "final_answer": answer,
        "trajectory": state["trajectory"] + [
            "Supervisor combined worker results."
        ]
    }


# 7. BUILD LANGGRAPH WORKFLOW

builder = StateGraph(AgentState)

builder.add_node("plan", plan_tasks)
builder.add_node("supervisor", supervisor)
builder.add_node("researcher", researcher)
builder.add_node("math", math_worker)
builder.add_node("combine", combine_results)

builder.add_edge(START, "plan")

builder.add_edge("plan", "supervisor")

builder.add_conditional_edges(
    "supervisor",
    route_worker,
    {
        "researcher": "researcher",
        "math": "math",
        "finish": "combine"
    }
)

builder.add_edge("researcher", "supervisor")
builder.add_edge("math", "supervisor")

builder.add_edge("combine", END)

app = builder.compile()


# 8. TEST PROMPTS

TEST_CASES = [
    {
        "query": (
            "How many days of paid annual leave "
            "do employees receive per year?"
        ),
        "expected_workers": ["researcher"],
        "expected_source": "annual_leave.md",
        "expected_math": None
    },
    {
        "query": "Calculate 24 * 7",
        "expected_workers": ["math"],
        "expected_source": None,
        "expected_math": "24 * 7 = 168"
    },
    {
        "query": (
            "What is the minimum employee password length? "
            "Calculate 12 * 2"
        ),
        "expected_workers": ["researcher", "math"],
        "expected_source": "password_security.md",
        "expected_math": "12 * 2 = 24"
    }
]


# 9. EXECUTE TEST CASES

def main():

    results = []

    for index, test in enumerate(
        TEST_CASES, start=1
    ):

        print("\n" + "=" * 60)
        print("TEST:", index)
        print("Prompt:", test["query"])

        initial_state = {
            "query": test["query"],
            "pending_workers": [],
            "next_worker": "",
            "research_query": "",
            "math_expression": "",
            "research_results": [],
            "math_result": "",
            "workers_used": [],
            "trajectory": [],
            "final_answer": ""
        }

        result = app.invoke(
            initial_state,
            config={"recursion_limit": 15}
        )

        routing_passed = (
            result["workers_used"]
            == test["expected_workers"]
        )

        source_passed = (
            test["expected_source"] is None
            or any(
                item["source"] ==
                test["expected_source"]
                for item in result["research_results"]
            )
        )

        math_passed = (
            test["expected_math"] is None
            or result["math_result"]
            == test["expected_math"]
        )

        passed = (
            routing_passed
            and source_passed
            and math_passed
        )

        print("\nWorkers used:", result["workers_used"])
        print("\nFinal answer:")
        print(result["final_answer"])

        print("\nTrajectory:")

        for step in result["trajectory"]:

            print("-", step)

        print("\nResult:", "PASS" if passed else "FAIL")

        results.append({
            "test_id": index,
            "query": test["query"],
            "expected_workers":
                test["expected_workers"],
            "actual_workers":
                result["workers_used"],
            "routing_passed": routing_passed,
            "source_passed": source_passed,
            "math_passed": math_passed,
            "final_answer": result["final_answer"],
            "trajectory": result["trajectory"],
            "passed": passed
        })

    passed_tests = sum(
        item["passed"] for item in results
    )

    summary = {
        "total_tests": len(results),
        "passed_tests": passed_tests,
        "failed_tests": len(results) - passed_tests
    }

    report = {
        "summary": summary,
        "results": results
    }

    report_file = (
        OUTPUT /
        "ai07_activity_05_supervisor_report.json"
    )

    report_file.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\n===== SUPERVISOR TEST SUMMARY =====")
    print(json.dumps(summary, indent=4))

    print("\nReport saved:", report_file)


if __name__ == "__main__":

    main()
