
import json
from pathlib import Path

from sklearn.metrics.pairwise import cosine_similarity
from embedding_similarity import generate_embeddings


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "outputs"
OUTPUT.mkdir(exist_ok=True)


# Words for semantic comparison
WORDS = [
    "refund",
    "reimbursement",
    "payment",
    "football",
    "banana"
]


def main():

    print("\n===== GENERATING WORD EMBEDDINGS =====")

    embeddings = generate_embeddings(WORDS)

    print("Total words:", len(WORDS))
    print("Embedding shape:", embeddings.shape)

    # Calculate cosine similarity
    matrix = cosine_similarity(embeddings)

    print("\n===== SEMANTIC SIMILARITY =====")

    results = []

    # Compare refund with every other word
    for index in range(1, len(WORDS)):

        score = float(matrix[0, index])

        result = {
            "word_1": WORDS[0],
            "word_2": WORDS[index],
            "cosine_similarity": round(score, 4)
        }

        results.append(result)

        print(
            f"{WORDS[0]} vs {WORDS[index]}: "
            f"{score:.4f}"
        )

    # Find the word most similar to refund
    closest = max(
        results,
        key=lambda item: item["cosine_similarity"]
    )

    print("\n===== MOST SIMILAR WORD =====")
    print(closest["word_2"])
    print("Similarity:", closest["cosine_similarity"])

    explanation = (
        "Neural networks learn word embeddings by adjusting "
        "weights based on the contexts in which words appear. "
        "Refund and reimbursement frequently occur in similar "
        "financial and customer support contexts, so their "
        "vectors tend to have similar directions. "
        "Cosine similarity measures this vector alignment."
    )

    report = {
        "words": WORDS,
        "embedding_dimensions": embeddings.shape[1],
        "comparisons": results,
        "closest_word": closest,
        "explanation": explanation
    }

    output_file = (
        OUTPUT / "activity_02_word_embeddings.json"
    )

    output_file.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\nWord embedding report saved successfully!")


if __name__ == "__main__":
    main()
