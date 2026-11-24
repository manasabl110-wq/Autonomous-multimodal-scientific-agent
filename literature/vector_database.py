import os
import numpy as np
import chromadb


EMBEDDING_DIR = "data/embeddings"

DB_DIR = "data/chroma_db"

COLLECTION_NAME = "research_papers_cosine"


def store_embeddings():

    print("\n===== CHROMADB VECTOR DATABASE =====")

    if not os.path.exists(EMBEDDING_DIR):

        print("Embedding folder not found!")

        return

    client = chromadb.PersistentClient(
        path=DB_DIR
    )

    collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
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

        filepath = os.path.join(
            EMBEDDING_DIR,
            filename
        )

        print("\nProcessing:", filename)

        try:

            with np.load(
                filepath,
                allow_pickle=False
            ) as data:

                embeddings = data["embeddings"]

                chunk_ids = data["chunk_ids"].tolist()

                paper_ids = data["paper_ids"].tolist()

                texts = data["texts"].tolist()

                if "chunk_numbers" in data.files:

                    chunk_numbers = data["chunk_numbers"].tolist()

                else:

                    # Backward compatibility with older embeddings

                    chunk_numbers = [
                        int(str(chunk_id).rsplit("_", 1)[-1])
                        for chunk_id in chunk_ids
                    ]

                if "source_files" in data.files:

                    source_files = data["source_files"].tolist()

                else:

                    source_files = [
                        os.path.splitext(filename)[0] + ".txt"
                        for _ in chunk_ids
                    ]

            if not (
                len(embeddings)
                == len(chunk_ids)
                == len(paper_ids)
                == len(texts)
                == len(chunk_numbers)
                == len(source_files)
            ):

                raise ValueError(
                    "Embedding metadata length mismatch."
                )

            metadatas = []

            for i in range(len(texts)):

                metadatas.append({

                    "paper_id": str(paper_ids[i]),

                    "source_file": str(source_files[i]),

                    "chunk_number": int(chunk_numbers[i])

                })

            collection.upsert(

                ids=chunk_ids,

                embeddings=embeddings.tolist(),

                documents=texts,

                metadatas=metadatas

            )

            total_stored += len(texts)

            print("Stored chunks:", len(texts))

        except Exception as error:

            print("Error processing file:", error)

    print("\n===== SUMMARY =====")

    print("Total embeddings stored:", total_stored)

    print("Database location:", DB_DIR)

    print("Collection:", COLLECTION_NAME)

    print("Total records:", collection.count())

    print("\nChromaDB integration completed!")


if __name__ == "__main__":

    store_embeddings()