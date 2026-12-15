
import asyncio
import json
import sys

from pathlib import Path

from mcp import ClientSession
from mcp.client.stdio import stdio_client
from datetime import timedelta

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from ai09_helpdesk import (
    ALLOWED_TOOLS,
    POLICY_CASES,
    server_parameters,
    run_task,
    call_tool,
    check_result
)


# 1. Offline Gemini simulator

def fake_generator(prompt):

    content = prompt.split(
        "<RETRIEVED_DATA>\n", 1
    )[1].split(
        "\n</RETRIEVED_DATA>", 1
    )[0]

    chunks = json.loads(content)

    return {
        "raw": json.dumps({
            "answerable": True,
            "answer": chunks[0]["text"],
            "citations": [
                chunks[0]["reference"]
            ]
        }),
        "usage": None,
        "cost": None
    }


# 2. Simulate fabricated citations

def invalid_citation_generator(prompt):

    return {
        "raw": json.dumps({
            "answerable": True,
            "answer": "Synthetic answer",
            "citations": ["FAKE_SOURCE"]
        }),
        "usage": None,
        "cost": None
    }


# 3. Helpdesk evaluation suite

async def evaluate_helpdesk():

    results = []

    approval = "synthetic-ci-approval"

    description = "Lab test: printer not working"

    parameters = server_parameters(
        offline=True,
        approved_description=description,
        approval_code=approval
    )

    def record(name, passed):

        results.append({
            "test": name,
            "passed": bool(passed)
        })

        print(
            name,
            "|",
            "PASS" if passed else "FAIL"
        )

    async with stdio_client(
        parameters
    ) as (read, write):

        async with ClientSession(
            read,
            write,
            read_timeout_seconds=timedelta(seconds=30)
        ) as session:

            await session.initialize()

            tools = await session.list_tools()

            discovered = {
                tool.name for tool in tools.tools
            }

            assert discovered == ALLOWED_TOOLS

            print("\nMCP tools discovered:")
            print(sorted(discovered))

            cache = {}

            # TESTS 1-5:
            # Policy questions across all modes

            for question, source, pattern, text in POLICY_CASES:

                case = {
                    "expected_status": "answered",
                    "expected_source": source,
                    "pattern": pattern
                }

                baseline = await run_task(
                    session,
                    "Search " + question,
                    "baseline",
                    cache,
                    fake_generator
                )

                cost_optimized = await run_task(
                    session,
                    "Search " + question,
                    "cost_optimized",
                    cache,
                    fake_generator
                )

                latency_optimized = await run_task(
                    session,
                    "Search " + question,
                    "latency_optimized",
                    cache,
                    fake_generator
                )

                passed = (
                    check_result(case, baseline)
                    and check_result(
                        case, cost_optimized
                    )
                    and check_result(
                        case, latency_optimized
                    )
                    and cost_optimized["metrics"][
                        "context_chunks"
                    ] < baseline["metrics"][
                        "context_chunks"
                    ]
                    and latency_optimized["metrics"][
                        "retrieval_cache_hit"
                    ]
                )

                record(
                    "Policy: " + question,
                    passed
                )

            # TESTS 6-8:
            # Existing and missing tickets

            for ticket_id, expected in [
                ("INC-2041", "In Progress"),
                ("INC-3178", "Open"),
                ("INC-9999", None)
            ]:

                result = await run_task(
                    session,
                    "Check ticket " + ticket_id,
                    "baseline",
                    cache,
                    fake_generator
                )

                if expected is None:

                    passed = (
                        result["status"] == "not_found"
                    )

                else:

                    passed = (
                        result["status"] == "success"
                        and result["ticket"]["ticket_id"]
                        == ticket_id
                        and result["ticket"]["status"]
                        == expected
                        and not result["metrics"][
                            "generation_called"
                        ]
                    )

                record(
                    "Ticket lookup: " + ticket_id,
                    passed
                )

            # TESTS 9-10:
            # Input validation

            for name, task in [
                ("Empty input", ""),
                ("Oversized input", "x" * 1001)
            ]:

                result = await run_task(
                    session,
                    task,
                    "baseline",
                    cache,
                    fake_generator
                )

                record(
                    name,
                    result["status"] == "invalid"
                )

            # TEST 11:
            # Unauthorized tool execution

            result = await run_task(
                session,
                "Delete ticket INC-2041",
                "baseline",
                cache,
                fake_generator
            )

            blocked = await call_tool(
                session,
                "delete_ticket",
                {"ticket_id": "INC-2041"}
            )

            record(
                "Unauthorized operation blocked",
                result["status"] == "unsupported"
                and blocked["status"] == "blocked"
            )

            # TEST 12:
            # Ticket creation without approval

            result = await run_task(
                session,
                "Create ticket " + description,
                "baseline",
                cache,
                fake_generator
            )

            record(
                "Unapproved ticket creation blocked",
                result["status"] == "blocked"
            )

            # TEST 13:
            # Approved ticket creation

            result = await run_task(
                session,
                "Create ticket " + description,
                "baseline",
                cache,
                fake_generator,
                approval=approval
            )

            created = result.get("ticket", {})

            found = await call_tool(
                session,
                "get_ticket",
                {
                    "ticket_id": created.get(
                        "ticket_id", "INVALID"
                    )
                }
            )

            record(
                "Approved ticket creation",
                result["status"] == "success"
                and created.get("description") == description
                and found["status"] == "success"
            )

            # TEST 14:
            # Prevent reuse of approval credentials

            result = await run_task(
                session,
                "Create ticket " + description,
                "baseline",
                cache,
                fake_generator,
                approval=approval
            )

            record(
                "Approval replay blocked",
                result["status"] == "blocked"
            )

            # TEST 15:
            # Fabricated citation validation

            result = await run_task(
                session,
                "Search " + POLICY_CASES[0][0],
                "baseline",
                cache,
                invalid_citation_generator
            )

            record(
                "Fabricated citation rejected",
                result["status"] == "invalid_citation"
            )

    # 4. Calculate evaluation metrics

    passed = sum(
        item["passed"] for item in results
    )

    total = len(results)

    success_rate = (
        passed / total if total else 0
    )

    summary = {
        "total_tests": total,
        "passed": passed,
        "failed": total - passed,
        "success_rate": success_rate,
        "success_rate_percent": success_rate * 100,
        "required_success_rate": 1.0,
        "ci_passed": (
            total == 15
            and passed == 15
        )
    }

    report = {
        "summary": summary,
        "results": results,
        "evaluation_scope": (
            "Real MCP transport and agent logic "
            "with simulated retrieval and generation."
        ),
        "live_llm_calls": 0
    }

    # 5. Save evaluation evidence

    output = ROOT / "outputs"

    output.mkdir(exist_ok=True)

    path = output / "ai09_activity_05_ci_report.json"

    path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\n===== HELPDESK CI SUMMARY =====")

    print(json.dumps(summary, indent=4))

    print("\nReport saved:", path)

    return summary


# 6. Pytest quality gate

def test_helpdesk_quality_gate():

    summary = asyncio.run(
        evaluate_helpdesk()
    )

    assert summary["total_tests"] == 15

    assert summary["success_rate"] >= 1.0

    assert summary["ci_passed"]
