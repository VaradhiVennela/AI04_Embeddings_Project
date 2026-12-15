
FROM python:3.13-slim

# Install uv directly from PyPI
RUN python -m pip install --no-cache-dir uv

WORKDIR /app

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV UV_PROJECT_ENVIRONMENT=/opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy dependency configuration
COPY deploy/ai10/pyproject.toml .
COPY deploy/ai10/uv.lock .

# Install locked dependencies
RUN uv sync --locked --no-dev --no-install-project

# Copy application source code
COPY src/ ./src/

# Create runtime directories
RUN mkdir -p /app/cache /app/outputs

EXPOSE 8000

CMD ["uvicorn", "ai10_hardened:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
