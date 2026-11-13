import os
import json

# Input and output directories
INPUT_DIR = "data/cleaned_text"
OUTPUT_DIR = "data/chunks"

# Chunk configuration (word-based)
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150


def chunk_text(text):
    """
    Split research paper text into overlapping chunks.
    """

    words = text.split()

    chunks = []

    step = CHUNK_SIZE - CHUNK_OVERLAP

    for start in range(0, len(words), step):

        chunk_words = words[start:start + CHUNK_SIZE]

        if not chunk_words:
            break

        chunk = " ".join(chunk_words)

        chunks.append(chunk)

        # Stop after processing the final chunk
        if start + CHUNK_SIZE >= len(words):
            break

    return chunks


def process_files():

    print("\n======================================")
    print("       RESEARCH PAPER CHUNKING")
    print("======================================")

    # Check input directory
    if not os.path.exists(INPUT_DIR):
        print("Cleaned text folder not found!")
        print("Please run text_cleaner.py first.")
        return

    # Find all text files
    files = [
        filename for filename in os.listdir(INPUT_DIR)
        if filename.lower().endswith(".txt")
    ]

    if not files:
        print("No cleaned text files found!")
        return

    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    total_chunks = 0
    successful = 0
    failed = 0

    for index, filename in enumerate(files, start=1):

        filepath = os.path.join(INPUT_DIR, filename)

        paper_id = os.path.splitext(filename)[0]

        print(f"\n[{index}/{len(files)}] Processing: {filename}")

        try:

            # Read cleaned text
            with open(filepath, "r", encoding="utf-8") as file:
                text = file.read()

            if not text.strip():
                print("Empty document. Skipping.")
                failed += 1
                continue

            # Generate chunks
            chunks = chunk_text(text)

            # Prepare chunk records
            records = []

            for chunk_index, chunk in enumerate(chunks, start=1):

                records.append({
                    "chunk_id": f"{paper_id}_{chunk_index}",
                    "paper_id": paper_id,
                    "source_file": filename,
                    "chunk_number": chunk_index,
                    "chunk_size_words": len(chunk.split()),
                    "text": chunk
                })

            # Save chunks as JSON
            output_path = os.path.join(
                OUTPUT_DIR,
                paper_id + ".json"
            )

            with open(output_path, "w", encoding="utf-8") as file:

                json.dump(
                    records,
                    file,
                    indent=4,
                    ensure_ascii=False
                )

            print("Chunking successful!")
            print("Total words:", len(text.split()))
            print("Chunks generated:", len(chunks))
            print("Saved to:", output_path)

            total_chunks += len(chunks)
            successful += 1

        except Exception as error:

            print("Chunking failed:", error)
            failed += 1

    # Final summary
    print("\n======================================")
    print("          CHUNKING SUMMARY")
    print("======================================")

    print("Total papers:", len(files))
    print("Successful:", successful)
    print("Failed:", failed)
    print("Total chunks generated:", total_chunks)

    print("\nChunk size:", CHUNK_SIZE, "words")
    print("Chunk overlap:", CHUNK_OVERLAP, "words")
    print("Output directory:", OUTPUT_DIR)

    print("\nText chunking completed!")


if __name__ == "__main__":
    process_files()