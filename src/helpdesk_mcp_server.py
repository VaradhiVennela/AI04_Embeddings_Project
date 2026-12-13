import re

from mcp.server.fastmcp import FastMCP

mcp = FastMCP(
    "IT-Helpdesk-MCP",
    host="127.0.0.1",
    port=8001
)

retriever = None


# TOOL 1: KNOWLEDGE BASE SEARCH

@mcp.tool()
def search_kb(query: str) -> dict:
    """Search HR and IT policies using hybrid RAG."""

    global retriever

    query = query.strip()

    if not query or len(query) > 1000:
        return {
            "status": "invalid_input",
            "message": "Invalid query."
        }

    # Reuse Day 13 RAG v2

    if retriever is None:
        from rag_v2 import Retriever
        retriever = Retriever()

    retrieved, details, stats = retriever.retrieve(
        query,
        mode="v2"
    )

    results = [
        {
            "source": chunk["source"],
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"],
            "similarity": round(chunk["similarity"], 4)
        }
        for chunk in retrieved
        if chunk["accepted"]
    ]

    return {
        "status": (
            "results_found"
            if results
            else "insufficient_evidence"
        ),
        "results_count": len(results),
        "results": results
    }


# TOOL 2: GET TICKET

@mcp.tool()
def get_ticket(ticket_id: str) -> dict:
    """Retrieve helpdesk ticket status."""

    ticket_id = ticket_id.strip().upper()

    if not re.fullmatch(r"INC-[A-Z0-9]{4,12}", ticket_id):
        return {
            "status": "invalid_input",
            "message": "Invalid ticket ID."
        }

    tickets = {
        "INC-2041": "In Progress",
        "INC-3178": "Resolved",
        "INC-5012": "Open"
    }

    if ticket_id not in tickets:
        return {
            "status": "not_found",
            "ticket_id": ticket_id
        }

    return {
        "status": "found",
        "ticket_id": ticket_id,
        "ticket_status": tickets[ticket_id]
    }


if __name__ == "__main__":
    print("Starting MCP Helpdesk Server...")
    mcp.run(transport="streamable-http")