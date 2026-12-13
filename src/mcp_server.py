
import sys
import time
import logging

from functools import partial
from contextlib import redirect_stdout

from mcp.server.fastmcp import FastMCP


# Keep stdout reserved for MCP protocol messages.

with redirect_stdout(sys.stderr):

    import policy_rag
    import embedding_service
    import embedding_similarity


# Redirect existing retriever diagnostic prints
# to stderr without modifying previous files.

for module in (
    policy_rag,
    embedding_service,
    embedding_similarity
):

    module.print = partial(
        print,
        file=sys.stderr
    )


# ----------------------------------------
# 1. LOGGING
# ----------------------------------------

logging.basicConfig(
    level=logging.INFO,
    stream=sys.stderr,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("policy_mcp")


# ----------------------------------------
# 2. CREATE MCP SERVER
# ----------------------------------------

mcp = FastMCP("HR-IT-Policy-Search")


# ----------------------------------------
# 3. REGISTER SEARCH TOOL
# ----------------------------------------

@mcp.tool()
def search_docs(query: str) -> dict:
    """
    Search synthetic HR and IT policy documents.

    Returns relevant policy chunks, source filenames,
    section names, similarity scores and citation IDs.

    This tool is read-only with respect to policy
    documents and the vector index.

    Use returned evidence only. If evidence is
    insufficient, do not invent policy information.
    """

    query = query.strip()

    if not query:

        raise ValueError("Query cannot be empty.")

    if len(query) > 2000:

        raise ValueError("Query is too long.")

    start = time.perf_counter()

    logger.info("Document search requested")

    # Reuse the original Day 12 retriever.

    retrieved = policy_rag.retrieve(
        query=query,
        k=4,
        threshold=policy_rag.RELEVANCE_THRESHOLD
    )

    accepted = [
        chunk
        for chunk in retrieved
        if chunk["accepted"]
    ]

    # Return only accepted document evidence.

    results = []

    for index, chunk in enumerate(
        accepted, start=1
    ):

        results.append({
            "rank": index,
            "chunk_id": chunk["chunk_id"],
            "source": chunk["source"],
            "department": chunk["department"],
            "section": chunk["section"],
            "text": chunk["text"],
            "similarity": round(
                chunk["similarity"], 6
            )
        })

    elapsed = round(
        time.perf_counter() - start, 4
    )

    status = (
        "results_found"
        if results
        else "insufficient_relevance"
    )

    logger.info(
        "Search completed | results=%s | latency=%s",
        len(results),
        elapsed
    )

    return {
        "query": query,
        "status": status,
        "threshold": policy_rag.RELEVANCE_THRESHOLD,
        "results_count": len(results),
        "results": results,
        "instruction": (
            "Answer only from relevant evidence "
            "and cite the source chunk IDs. "
            "If the requested fact is missing, "
            "say I don't know."
        ),
        "execution_seconds": elapsed
    }


# ----------------------------------------
# 4. START STDIO SERVER
# ----------------------------------------

if __name__ == "__main__":

    logger.info("Starting HR-IT MCP server")

    mcp.run(transport="stdio")
