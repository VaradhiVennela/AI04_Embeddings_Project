
import asyncio
import json
import sys

from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


ROOT = Path(__file__).resolve().parents[1]

SERVER = ROOT / "src" / "mcp_server.py"

OUTPUT = ROOT / "outputs"
OUTPUT.mkdir(exist_ok=True)


TEST_CASES = [
    {
        "query": (
            "How many days of paid annual leave "
            "do employees receive per year?"
        ),
        "expected_source": "annual_leave.md"
    },
    {
        "query": (
            "What is the minimum employee "
            "password length?"
        ),
        "expected_source": "password_security.md"
    },
    {
        "query": (
            "What is the boiling point of "
            "pure water at sea level?"
        ),
        "expected_source": None
    }
]


def extract_result(response):

    structured = getattr(
        response,
        "structuredContent",
        None
    )

    if structured is not None:

        return structured

    for item in response.content:

        if item.type == "text":

            return json.loads(item.text)

    raise ValueError("No JSON tool result found.")


async def main():

    parameters = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER)],
        cwd=str(ROOT)
    )

    results = []

    async with stdio_client(parameters) as (
        read_stream,
        write_stream
    ):

        async with ClientSession(
            read_stream,
            write_stream
        ) as session:

            # 1. Initialize connection.

            await session.initialize()

            print("MCP connection established.")

            # 2. Discover available tools.

            tools = await session.list_tools()

            tool_names = [
                tool.name
                for tool in tools.tools
            ]

            print("Available tools:", tool_names)

            assert tool_names == ["search_docs"]

            # 3. Invoke search tool.

            for index, test in enumerate(
                TEST_CASES, start=1
            ):

                print("\n" + "=" * 60)
                print("TEST:", index)
                print("Query:", test["query"])

                response = await session.call_tool(
                    "search_docs",
                    arguments={
                        "query": test["query"]
                    }
                )

                if response.isError:

                    raise RuntimeError(
                        str(response.content)
                    )

                data = extract_result(response)

                sources = [
                    item["source"]
                    for item in data["results"]
                ]

                if test["expected_source"]:

                    passed = (
                        data["status"] == "results_found"
                        and test["expected_source"]
                        in sources
                    )

                else:

                    passed = (
                        data["status"]
                        == "insufficient_relevance"
                        and not data["results"]
                    )

                print(
                    json.dumps(
                        data,
                        indent=4
                    )
                )

                print(
                    "Test:",
                    "PASSED" if passed else "FAILED"
                )

                results.append({
                    "test_id": index,
                    "expected_source":
                        test["expected_source"],
                    "response": data,
                    "passed": passed
                })

    passed_tests = sum(
        result["passed"]
        for result in results
    )

    summary = {
        "server": "HR-IT-Policy-Search",
        "tools_discovered": tool_names,
        "transport": "stdio",
        "total_tests": len(results),
        "passed_tests": passed_tests,
        "failed_tests": len(results) - passed_tests
    }

    report = {
        "summary": summary,
        "results": results
    }

    output_file = (
        OUTPUT /
        "ai07_activity_01_mcp_report.json"
    )

    output_file.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\n===== MCP TEST SUMMARY =====")

    print(json.dumps(summary, indent=4))

    print("\nReport saved:", output_file)


if __name__ == "__main__":

    asyncio.run(main())
