
import os
import time
import math
import hmac
import asyncio
import logging

from pathlib import Path
from collections import deque
from functools import lru_cache
from contextlib import nullcontext, asynccontextmanager

from dotenv import load_dotenv

from fastapi import (
    FastAPI,
    HTTPException,
    Query,
    Security
)

from fastapi.security import APIKeyHeader

from ai10_api import (
    AskRequest,
    AskResponse,
    HealthResponse,
    process_question
)

from ai10_reliability import (
    make_reliable_generator,
    is_retryable
)


# ========================================
# 1. CONFIGURATION
# ========================================

ROOT = Path(__file__).resolve().parents[1]

load_dotenv(ROOT / ".env")

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger("ai10-hardened")

PRIMARY_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.1-flash-lite"
)

FALLBACK_MODEL = os.getenv(
    "GEMINI_FALLBACK_MODEL",
    ""
)

RATE_LIMIT = 10
RATE_WINDOW = 60

REQUEST_TIMEOUT = 50

PROMPT_VERSION = "policy-v1"

REQUEST_HISTORY = deque()

REQUEST_LOCK = asyncio.Lock()

api_key_header = APIKeyHeader(
    name="X-API-Key",
    auto_error=False
)


# ========================================
# 2. RESPONSE MODEL
# ========================================

class HardenedResponse(AskResponse):

    fallback_used: bool = False
    prompt_version: str = PROMPT_VERSION
    trace_id: str | None = None


# ========================================
# 3. LANGFUSE OBSERVABILITY
# ========================================

@lru_cache(maxsize=1)
def get_tracer():

    if not (
        os.getenv("LANGFUSE_PUBLIC_KEY")
        and os.getenv("LANGFUSE_SECRET_KEY")
    ):
        return None

    try:

        from langfuse import get_client

        return get_client()

    except Exception:

        logger.warning("Observability unavailable")

        return None


def observation(name, **kwargs):

    tracer = get_tracer()

    if tracer is None:
        return nullcontext(None)

    try:

        return tracer.start_as_current_observation(
            name=name,
            **kwargs
        )

    except Exception:

        logger.warning("Trace initialization failed")

        return nullcontext(None)


def update_span(span, **kwargs):

    if span is not None:

        try:
            span.update(**kwargs)

        except Exception:
            logger.warning("Trace update failed")


@asynccontextmanager
async def lifespan(app):

    yield

    tracer = get_tracer()

    if tracer is not None:

        try:
            await asyncio.to_thread(tracer.flush)

        except Exception:
            logger.warning("Trace flush failed")


app = FastAPI(
    title="AI10 Secure RAG Helpdesk API",
    description="Authenticated and observable policy assistant",
    version="2.0.0",
    lifespan=lifespan
)


# ========================================
# 4. AUTHENTICATION
# ========================================

def authenticate(api_key):

    expected = os.getenv("AI10_API_KEY", "")

    if not expected:

        raise HTTPException(
            status_code=503,
            detail="Authentication is not configured."
        )

    if not api_key or not hmac.compare_digest(
        api_key.encode("utf-8"),
        expected.encode("utf-8")
    ):

        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key."
        )


# ========================================
# 5. RATE LIMITING
# ========================================

def enforce_rate_limit():

    now = time.monotonic()

    while (
        REQUEST_HISTORY
        and now - REQUEST_HISTORY[0] >= RATE_WINDOW
    ):

        REQUEST_HISTORY.popleft()

    if len(REQUEST_HISTORY) >= RATE_LIMIT:

        retry_after = max(
            1,
            math.ceil(
                RATE_WINDOW
                - (now - REQUEST_HISTORY[0])
            )
        )

        raise HTTPException(
            status_code=429,
            detail="Request limit exceeded.",
            headers={
                "Retry-After": str(retry_after)
            }
        )

    REQUEST_HISTORY.append(now)


# ========================================
# 6. MODEL CONFIGURATION
# ========================================

@lru_cache(maxsize=4)
def get_model_generator(model, attempts):

    return make_reliable_generator(
        model_name=model,
        timeout_ms=15000,
        max_attempts=attempts
    )


# ========================================
# 7. OBSERVED LLM GENERATION
# ========================================

def generate_with_model(model, prompt, attempts):

    with observation(
        "llm-generation",
        as_type="generation",
        model=model,
        metadata={
            "prompt_version": PROMPT_VERSION,
            "max_attempts": attempts
        }
    ) as span:

        try:

            generator = get_model_generator(
                model,
                attempts
            )

            result = generator(prompt)

            fields = {
                "output": "Generation completed"
            }

            if result.get("usage") is not None:

                fields["usage_details"] = (
                    result["usage"]
                )

            if result.get("cost") is not None:

                fields["cost_details"] = {
                    "total": result["cost"]
                }

            update_span(span, **fields)

            return result

        except Exception as error:

            update_span(
                span,
                level="ERROR",
                status_message=type(error).__name__
            )

            raise


# ========================================
# 8. FALLBACK MODEL
# ========================================

def generate_with_fallback(prompt):

    try:

        result = generate_with_model(
            PRIMARY_MODEL,
            prompt,
            attempts=2
        )

        return result, PRIMARY_MODEL, False

    except Exception as error:

        code = getattr(error, "code", None)

        if not is_retryable(error) and code != 404:
            raise

        if not FALLBACK_MODEL:
            raise

        if FALLBACK_MODEL == PRIMARY_MODEL:
            raise

        logger.warning(
            "Primary model failed. Switching to fallback."
        )

        result = generate_with_model(
            FALLBACK_MODEL,
            prompt,
            attempts=1
        )

        return result, FALLBACK_MODEL, True


# ========================================
# 9. OBSERVABLE RAG PROCESSING
# ========================================

def hardened_process(question, top_k):

    started = time.perf_counter()

    selected_model = "none"

    fallback_used = False

    trace_id = None

    def generator(prompt):

        nonlocal selected_model
        nonlocal fallback_used

        result, selected_model, fallback_used = (
            generate_with_fallback(prompt)
        )

        return result

    with observation(
        "ai10-api-request",
        as_type="agent",
        metadata={
            "top_k": top_k,
            "prompt_version": PROMPT_VERSION
        }
    ) as span:

        if span is not None:

            trace_id = getattr(
                span,
                "trace_id",
                None
            )

        try:

            response = process_question(
                question,
                top_k,
                generator=generator
            )

            update_span(
                span,
                output={
                    "status": response.status,
                    "model": selected_model,
                    "fallback_used": fallback_used,
                    "retrieved_chunks": response.retrieved_chunks,
                    "estimated_cost_usd": response.estimated_cost_usd,
                    "latency_seconds": round(
                        time.perf_counter() - started,
                        4
                    )
                }
            )

        except Exception as error:

            update_span(
                span,
                level="ERROR",
                status_message=type(error).__name__
            )

            raise

    data = response.model_dump()

    data["model"] = selected_model

    return HardenedResponse(
        **data,
        fallback_used=fallback_used,
        trace_id=trace_id
    )


# ========================================
# 10. HEALTH ENDPOINT
# ========================================

@app.get(
    "/health",
    response_model=HealthResponse
)
async def health():

    return HealthResponse(
        status="healthy",
        service="AI10 Secure RAG API",
        version="2.0.0"
    )


# ========================================
# 11. CONCURRENCY SLOT RELEASE
# ========================================

def release_request(task):

    try:

        if not task.cancelled():
            task.exception()

    finally:

        REQUEST_LOCK.release()


# ========================================
# 12. SECURE ASK ENDPOINT
# ========================================

@app.post(
    "/ask",
    response_model=HardenedResponse
)
async def ask(
    request: AskRequest,
    top_k: int = Query(
        default=4,
        ge=1,
        le=4
    ),
    api_key: str | None = Security(api_key_header)
):

    authenticate(api_key)

    enforce_rate_limit()

    if REQUEST_LOCK.locked():

        raise HTTPException(
            status_code=429,
            detail="Assistant is busy. Please retry shortly.",
            headers={
                "Retry-After": "2"
            }
        )

    await REQUEST_LOCK.acquire()

    task = asyncio.create_task(
        asyncio.to_thread(
            hardened_process,
            request.question,
            top_k
        )
    )

    task.add_done_callback(release_request)

    try:

        return await asyncio.wait_for(
            asyncio.shield(task),
            timeout=REQUEST_TIMEOUT
        )

    except asyncio.TimeoutError:

        logger.warning("Request deadline exceeded")

        raise HTTPException(
            status_code=504,
            detail=(
                "The assistant is taking too long. "
                "Please try again shortly."
            )
        )

    except HTTPException:

        raise

    except Exception as error:

        logger.error(
            "Assistant unavailable | error_type=%s",
            type(error).__name__
        )

        raise HTTPException(
            status_code=503,
            detail=(
                "The assistant is temporarily unavailable. "
                "Please try again later."
            )
        )
