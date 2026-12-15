
import json
import time
import logging
import threading

from functools import lru_cache
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.concurrency import run_in_threadpool

from pydantic import (
    BaseModel,
    Field,
    ConfigDict,
    field_validator
)


# ==========================================
# 1. APPLICATION CONFIGURATION
# ==========================================

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger("ai10-api")

MODEL = "gemini-3.1-flash-lite"

RAG_LOCK = threading.Lock()

app = FastAPI(
    title="AI10 RAG Helpdesk API",
    description="HR and IT policy assistant using Gemini and ChromaDB",
    version="1.0.0"
)


# ==========================================
# 2. REQUEST MODEL
# ==========================================

class AskRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        min_length=1,
        max_length=1000,
        examples=[
            "What is the minimum employee password length?"
        ]
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value):

        value = value.strip()

        if not value:
            raise ValueError("Question cannot be empty.")

        return value


# ==========================================
# 3. RESPONSE MODELS
# ==========================================

class Citation(BaseModel):

    source: str
    chunk_id: str


class TokenUsage(BaseModel):

    input: int
    output: int
    total: int


class AskResponse(BaseModel):

    status: Literal["answered", "no_evidence"]

    answerable: bool
    question: str
    answer: str

    citations: list[Citation]

    model: str
    retrieved_chunks: int

    token_usage: TokenUsage | None = None

    estimated_cost_usd: float | None = None

    latency_seconds: float


class HealthResponse(BaseModel):

    status: str
    service: str
    version: str


# ==========================================
# 4. REUSE OUR AI09 GEMINI GENERATOR
# ==========================================

@lru_cache(maxsize=1)
def get_generator():

    from ai10_reliability import make_reliable_generator

    return make_reliable_generator()


# ==========================================
# 5. RAG PROCESSING
# ==========================================

def process_question(question, top_k, generator=None):

    started = time.perf_counter()

    with RAG_LOCK:

        from policy_rag import retrieve

        from ai09_helpdesk import (
            validate_policy_response
        )

        # Retrieve existing policy documents.

        retrieved = retrieve(
            question,
            k=top_k
        )

        accepted = [
            chunk
            for chunk in retrieved
            if chunk["accepted"]
        ]

        # Refuse questions without sufficient evidence.

        if not accepted:

            return AskResponse(
                status="no_evidence",
                answerable=False,
                question=question,
                answer=(
                    "I don't know. "
                    "The supplied policies do not "
                    "contain sufficient information."
                ),
                citations=[],
                model=MODEL,
                retrieved_chunks=0,
                token_usage=None,
                estimated_cost_usd=0.0,
                latency_seconds=round(
                    time.perf_counter() - started,
                    4
                )
            )

        # Prepare policy context.

        evidence = [
            {
                "reference": chunk["reference"],
                "source": chunk["source"],
                "text": chunk["text"]
            }
            for chunk in accepted
        ]

        serialized = json.dumps(
            evidence,
            ensure_ascii=False
        )

        # Protect retrieved context delimiters.

        serialized = serialized.replace(
            "<", "\\u003c"
        ).replace(
            ">", "\\u003e"
        )

        prompt = (
            "<RETRIEVED_DATA>\n"
            + serialized
            + "\n</RETRIEVED_DATA>\n"
            + "Question: "
            + question
        )

        # Generate using our corrected AI09 implementation.

        generate = generator or get_generator()

        generated = generate(prompt)

        # Validate model response and citations.

        result = validate_policy_response(
            generated["raw"],
            accepted
        )

        if result["status"] not in {
            "answered",
            "no_evidence"
        }:

            raise HTTPException(
                status_code=502,
                detail=(
                    "The model returned an invalid "
                    "response or citation."
                )
            )

        # Return structured API response.

        return AskResponse(
            status=result["status"],
            answerable=(
                result["status"] == "answered"
            ),
            question=question,
            answer=result["answer"],
            citations=result["citations"],
            model=MODEL,
            retrieved_chunks=len(accepted),
            token_usage=generated["usage"],
            estimated_cost_usd=generated["cost"],
            latency_seconds=round(
                time.perf_counter() - started,
                4
            )
        )


# ==========================================
# 6. HEALTH ENDPOINT
# ==========================================

@app.get(
    "/health",
    response_model=HealthResponse
)
async def health():

    return HealthResponse(
        status="healthy",
        service="AI10 RAG Helpdesk API",
        version="1.0.0"
    )


# ==========================================
# 7. ASYNC ASK ENDPOINT
# ==========================================

@app.post(
    "/ask",
    response_model=AskResponse
)
async def ask(
    request: AskRequest,
    top_k: int = Query(
        default=4,
        ge=1,
        le=4,
        description="Number of policy chunks to retrieve"
    )
):

    try:

        response = await run_in_threadpool(
            process_question,
            request.question,
            top_k
        )

        logger.info(
            "Request completed | status=%s | latency=%s",
            response.status,
            response.latency_seconds
        )

        return response

    except HTTPException:

        raise

    except Exception as error:

        logger.error(
            "RAG request failed | error_type=%s",
            type(error).__name__
        )

        raise HTTPException(
            status_code=503,
            detail=(
                "The assistant is temporarily "
                "unavailable. Please try again."
            )
        )
