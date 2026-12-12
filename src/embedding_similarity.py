
import os
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dotenv import load_dotenv
from google import genai
from google.genai import types
from sklearn.metrics.pairwise import cosine_similarity


# Project configuration
ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

API_KEY = os.getenv("GEMINI_API_KEY")

MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "gemini-embedding-001"
)

if not API_KEY:
    raise ValueError("GEMINI_API_KEY is missing.")

client = genai.Client(api_key=API_KEY)

OUTPUT = ROOT / "outputs"
OUTPUT.mkdir(exist_ok=True)


# Ten synthetic sentences
SENTENCES = [
    "I forgot my account password.",
    "I need to reset my login credentials.",
    "Python is a popular programming language.",
    "Developers use Python to build software.",
    "The customer was charged twice.",
    "There is a duplicate payment on my invoice.",
    "My package has not arrived yet.",
    "The shipment delivery is delayed.",
    "Football is a popular team sport.",
    "Players compete in a football match."
]


def generate_embeddings(sentences):

    response = client.models.embed_content(
        model=MODEL,
        contents=sentences,
        config=types.EmbedContentConfig(
            task_type="SEMANTIC_SIMILARITY",
            output_dimensionality=768
        )
    )

    embeddings = np.array(
        [item.values for item in response.embeddings],
        dtype=np.float32
    )

    return embeddings


def find_closest_pair(matrix):

    # Exclude comparisons of sentences with themselves
    upper = np.triu_indices(
        matrix.shape[0],
        k=1
    )

    scores = matrix[upper]

    best_index = np.argmax(scores)

    i = int(upper[0][best_index])
    j = int(upper[1][best_index])

    return i, j, float(matrix[i, j])


def main():

    print("\n===== GENERATING EMBEDDINGS =====")

    embeddings = generate_embeddings(SENTENCES)

    assert embeddings.shape == (len(SENTENCES), 768)
    assert np.isfinite(embeddings).all()
    assert (np.linalg.norm(embeddings, axis=1) > 0).all()

    print("Model:", MODEL)
    print("Total sentences:", len(SENTENCES))
    print("Embedding shape:", embeddings.shape)
    print("Vector dimensions:", embeddings.shape[1])

    # Print sentence references
    print("\n===== INPUT SENTENCES =====")

    labels = []

    for index, sentence in enumerate(SENTENCES):

        label = f"S{index + 1}"

        labels.append(label)

        print(f"{label}: {sentence}")

    # Display a small portion of an embedding
    print("\n===== SAMPLE EMBEDDING =====")
    print(embeddings[0][:10])

    # Calculate cosine similarity
    matrix = cosine_similarity(embeddings)

    assert np.allclose(matrix, matrix.T)
    assert np.allclose(np.diag(matrix), 1.0)

    similarity_df = pd.DataFrame(
        matrix,
        index=labels,
        columns=labels
    )

    print("\n===== COSINE SIMILARITY MATRIX =====")
    print(similarity_df.round(4).to_string())

    # Identify the closest pair
    i, j, score = find_closest_pair(matrix)

    print("\n===== CLOSEST SENTENCE PAIR =====")
    print(f"S{i + 1}: {SENTENCES[i]}")
    print(f"S{j + 1}: {SENTENCES[j]}")
    print("Cosine similarity:", round(score, 4))

    # Save similarity matrix
    similarity_df.to_csv(
        OUTPUT / "activity_01_similarity_matrix.csv"
    )

    # Save sentence references
    pd.DataFrame({
        "sentence_id": labels,
        "sentence": SENTENCES
    }).to_csv(
        OUTPUT / "activity_01_sentences.csv",
        index=False
    )

    # Save numerical embedding vectors
    np.save(
        OUTPUT / "activity_01_embeddings.npy",
        embeddings
    )

    # Save experiment report
    report = {
        "model": MODEL,
        "task_type": "SEMANTIC_SIMILARITY",
        "total_sentences": len(SENTENCES),
        "embedding_dimensions": embeddings.shape[1],
        "matrix_shape": list(matrix.shape),
        "closest_pair": {
            "sentence_1": SENTENCES[i],
            "sentence_2": SENTENCES[j],
            "similarity": score
        }
    }

    output_file = OUTPUT / "activity_01_report.json"

    output_file.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\nAll embedding outputs saved successfully!")


if __name__ == "__main__":
    main()
