import os
import numpy as np
import chromadb

EMBEDDING_DIR = "data/embeddings"
DB_DIR = "data/chroma_db"
COLLECTION_NAME = "research_papers"


def store_embeddings():

    print("\n===== CHROMADB VECTOR DATABASE =====")

    if not os.path.exists(EMBEDDING_DIR):
        print("Embedding folder not found!")
        return

    client = chromadb.PersistentClient(path=DB_DIR)

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME
    )

    files = [
        f for f in os.listdir(EMBEDDING_DIR)
        if f.endswith(".npz")
    ]

    if not files:
        print("No embedding files found!")
        return

    total_stored = 0

    for filename in files:

        filepath = os.path.join(EMBEDDING_DIR, filename)

        print("\nProcessing:", filename)

        data = np.load(filepath, allow_pickle=False)

        embeddings = data["embeddings"]
        chunk_ids = data["chunk_ids"].tolist()
        paper_ids = data["paper_ids"].tolist()
        texts = data["texts"].tolist()

        metadatas = [
            {
                "paper_id": str(paper_ids[i]),
                "source_file": filename
            }
            for i in range(len(texts))
        ]

        collection.upsert(
            ids=chunk_ids,
            embeddings=embeddings.tolist(),
            documents=texts,
            metadatas=metadatas
        )

        total_stored += len(texts)

        print("Stored chunks:", len(texts))

    print("\n===== SUMMARY =====")
    print("Total embeddings stored:", total_stored)
    print("Database location:", DB_DIR)
    print("Collection:", COLLECTION_NAME)
    print("Total records in database:", collection.count())
    print("\nChromaDB integration completed!")


if __name__ == "__main__":
    store_embeddings()