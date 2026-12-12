
import json
import hashlib
import time
from pathlib import Path

import numpy as np

from embedding_similarity import (
    generate_embeddings,
    MODEL
)


ROOT = Path(__file__).resolve().parents[1]

CACHE_DIR = ROOT / "cache"
OUTPUT_DIR = ROOT / "outputs"

CACHE_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

CACHE_FILE = CACHE_DIR / "embeddings_cache.json"

BATCH_SIZE = 4
DIMENSIONS = 768
TASK_TYPE = "SEMANTIC_SIMILARITY"

LAST_STATS = {}


# Generate a unique cache key
def text_hash(text):

    payload = {
        "text": text,
        "model": MODEL,
        "dimensions": DIMENSIONS,
        "task_type": TASK_TYPE
    }

    encoded = json.dumps(
        payload,
        sort_keys=True
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


# Load existing embeddings from disk
def load_cache():

    if CACHE_FILE.exists():

        return json.loads(
            CACHE_FILE.read_text(encoding="utf-8")
        )

    return {}


# Persist cache safely
def save_cache(cache):

    temporary_file = CACHE_FILE.with_suffix(".tmp")

    temporary_file.write_text(
        json.dumps(cache, indent=2),
        encoding="utf-8"
    )

    temporary_file.replace(CACHE_FILE)


# Main reusable embedding function
def embed(texts: list[str]) -> list[list[float]]:

    start_time = time.perf_counter()

    cache = load_cache()

    keys = [text_hash(text) for text in texts]

    missing = {}

    cache_hits = 0

    for key, text in zip(keys, texts):

        if key in cache:

            cache_hits += 1

        elif key not in missing:

            missing[key] = text

    missing_items = list(missing.items())

    api_calls = 0

    # Generate only missing embeddings
    for start in range(
        0, len(missing_items), BATCH_SIZE
    ):

        batch = missing_items[
            start:start + BATCH_SIZE
        ]

        batch_texts = [
            text for _, text in batch
        ]

        print(
            f"API batch: {len(batch_texts)} texts"
        )

        vectors = generate_embeddings(batch_texts)

        if vectors.shape != (
            len(batch_texts), DIMENSIONS
        ):
            raise ValueError(
                "Unexpected embedding dimensions."
            )

        if not np.isfinite(vectors).all():
            raise ValueError("Invalid embedding values.")

        api_calls += 1

        # Store generated embeddings
        for (key, _), vector in zip(batch, vectors):

            cache[key] = vector.tolist()

        # Preserve progress after each batch
        save_cache(cache)

    # Preserve original order and duplicate inputs
    results = [
        cache[key] for key in keys
    ]

    elapsed = round(
        time.perf_counter() - start_time,
        4
    )

    LAST_STATS.clear()

    LAST_STATS.update({
        "model": MODEL,
        "total_texts": len(texts),
        "cache_hits": cache_hits,
        "unique_cache_misses": len(missing),
        "duplicates_avoided": (
            len(texts) - cache_hits - len(missing)
        ),
        "api_calls": api_calls,
        "cache_entries": len(cache),
        "vector_dimension": (
            len(results[0]) if results else 0
        ),
        "execution_seconds": elapsed
    })

    print("\n===== EMBEDDING STATISTICS =====")

    for key, value in LAST_STATS.items():
        print(f"{key}: {value}")

    return results


def main():

    texts = [
        "I forgot my account password.",
        "The customer requested a refund.",
        "My package has not arrived.",
        "Python is a programming language.",
        "The application crashes frequently.",
        "The customer requested a refund.",
        "I need to reset my account password.",
        "The shipment delivery is delayed."
    ]

    print("\n===== FIRST EXECUTION =====")

    first_vectors = embed(texts)

    first_stats = LAST_STATS.copy()

    print("\n===== SECOND EXECUTION =====")

    second_vectors = embed(texts)

    second_stats = LAST_STATS.copy()

    # Validate output
    assert len(first_vectors) == len(texts)

    assert all(
        len(vector) == DIMENSIONS
        for vector in first_vectors
    )

    assert first_vectors == second_vectors

    # Duplicate texts should have identical vectors
    assert first_vectors[1] == first_vectors[5]

    # Second execution must use the cache
    assert second_stats["api_calls"] == 0

    print("\n===== VALIDATION =====")
    print("Vector dimensions verified.")
    print("Input order preserved.")
    print("Duplicate vectors verified.")
    print("Cache reuse verified.")
    print("All validation checks passed.")

    report = {
        "first_execution": first_stats,
        "second_execution": second_stats,
        "validation": "passed",
        "cache_file": str(
            CACHE_FILE.relative_to(ROOT)
        )
    }

    output_file = (
        OUTPUT_DIR /
        "activity_03_embedding_cache_report.json"
    )

    output_file.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\nEmbedding cache report saved successfully!")


if __name__ == "__main__":
    main()
