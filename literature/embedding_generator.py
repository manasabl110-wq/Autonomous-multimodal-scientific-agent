import os
import json
import numpy as np
from sentence_transformers import SentenceTransformer

INPUT_DIR = "data/chunks"
OUTPUT_DIR = "data/embeddings"
MODEL_NAME = "all-MiniLM-L6-v2"


def generate_embeddings():

    print("\n========== TEXT EMBEDDING GENERATION ==========")

    if not os.path.exists(INPUT_DIR):
        print("Chunks folder not found!")
        return

    files = [
        f for f in os.listdir(INPUT_DIR)
        if f.endswith(".json")
    ]

    if not files:
        print("No JSON chunk files found!")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("\nLoading embedding model...")
    model = SentenceTransformer(MODEL_NAME)

    total_chunks = 0

    for index, filename in enumerate(files, start=1):

        filepath = os.path.join(INPUT_DIR, filename)

        print(f"\n[{index}/{len(files)}] Processing {filename}")

        try:
            with open(filepath, "r", encoding="utf-8") as file:
                chunks = json.load(file)

            texts = [chunk["text"] for chunk in chunks]

            if not texts:
                print("No text found. Skipping.")
                continue

            embeddings = model.encode(
                texts,
                show_progress_bar=True,
                convert_to_numpy=True
            )

            output_filename = os.path.splitext(filename)[0] + ".npz"
            output_path = os.path.join(OUTPUT_DIR, output_filename)

            np.savez_compressed(
                output_path,
                embeddings=embeddings,
                chunk_ids=np.array([c["chunk_id"] for c in chunks]),
                paper_ids=np.array([c["paper_id"] for c in chunks]),
                texts=np.array(texts)
            )

            print("Successfully generated embeddings!")
            print("Total chunks:", len(chunks))
            print("Embedding shape:", embeddings.shape)
            print("Saved:", output_path)

            total_chunks += len(chunks)

        except Exception as error:
            print("Error:", error)

    print("\n========== SUMMARY ==========")
    print("Total papers:", len(files))
    print("Total embeddings:", total_chunks)
    print("Output folder:", OUTPUT_DIR)
    print("Embedding generation completed!")


if __name__ == "__main__":
    generate_embeddings()