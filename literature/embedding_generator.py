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

            if not isinstance(chunks, list):
                raise ValueError("Invalid chunk file format.")

            valid_chunks = [
                chunk for chunk in chunks
                if isinstance(chunk, dict)
                and isinstance(chunk.get("text"), str)
                and chunk["text"].strip()
            ]

            if not valid_chunks:
                print("No valid text chunks found.")
                continue

            texts = [chunk["text"] for chunk in valid_chunks]

            embeddings = model.encode(
                texts,
                show_progress_bar=True,
                convert_to_numpy=True
            )

            output_filename = os.path.splitext(filename)[0] + ".npz"

            output_path = os.path.join(
                OUTPUT_DIR,
                output_filename
            )

            np.savez_compressed(
                output_path,

                embeddings=embeddings,

                chunk_ids=np.array([
                    chunk["chunk_id"]
                    for chunk in valid_chunks
                ]),

                paper_ids=np.array([
                    chunk["paper_id"]
                    for chunk in valid_chunks
                ]),

                chunk_numbers=np.array([
                    chunk["chunk_number"]
                    for chunk in valid_chunks
                ]),

                source_files=np.array([
                    chunk["source_file"]
                    for chunk in valid_chunks
                ]),

                texts=np.array(texts)
            )

            print("Embeddings generated successfully!")

            print("Total chunks:", len(valid_chunks))
            print("Embedding shape:", embeddings.shape)
            print("Saved:", output_path)

            total_chunks += len(valid_chunks)

        except Exception as error:

            print("Error:", error)

    print("\n========== SUMMARY ==========")

    print("Total papers:", len(files))
    print("Total embeddings:", total_chunks)

    print("\nEmbedding generation completed!")


if __name__ == "__main__":

    generate_embeddings()