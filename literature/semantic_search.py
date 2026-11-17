import chromadb
from sentence_transformers import SentenceTransformer

# Database configuration
DB_DIR = "data/chroma_db"
COLLECTION_NAME = "research_papers"

# Load embedding model
print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# Connect to ChromaDB
client = chromadb.PersistentClient(path=DB_DIR)

collection = client.get_collection(
    name=COLLECTION_NAME
)


def search_research_papers(query, top_k=5):

    print("\nSearching research papers...")
    print("Question:", query)

    # Convert question into embedding
    query_embedding = model.encode(query).tolist()

    # Search ChromaDB
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )

    print("\n========== SEARCH RESULTS ==========")

    for i in range(len(results["ids"][0])):

        print("\nResult:", i + 1)

        print("Chunk ID:", results["ids"][0][i])

        print(
            "Paper ID:",
            results["metadatas"][0][i]["paper_id"]
        )

        print(
            "Similarity distance:",
            results["distances"][0][i]
        )

        print("\nRelevant Text:")
        print(results["documents"][0][i][:700])

        print("-----------------------------------")


if __name__ == "__main__":

    print("\n===== SCIENTIFIC RESEARCH SEARCH =====")

    while True:

        question = input(
            "\nEnter your research question (or type exit): "
        )

        if question.lower() == "exit":
            print("Search completed!")
            break

        if not question.strip():
            print("Please enter a question.")
            continue

        search_research_papers(question)