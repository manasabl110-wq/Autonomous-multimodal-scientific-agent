import chromadb
from sentence_transformers import SentenceTransformer


# =====================================
# 1. LOAD EMBEDDING MODEL
# =====================================

print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")


# =====================================
# 2. CONNECT TO CHROMADB
# =====================================

client = chromadb.PersistentClient(
    path="data/chroma_db"
)

collection = client.get_collection(
    name="research_papers_cosine"
)


# =====================================
# 3. SEMANTIC SEARCH FUNCTION
# =====================================

def search_research_papers(query, top_k=5):

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    total_records = collection.count()

    if total_records == 0:
        print("No research papers found.")
        return None

    print("\nSearching relevant research papers...")

    query_embedding = model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, total_records),
        include=["documents", "metadatas", "distances"]
    )

    documents = results["documents"][0] or []
    metadatas = results["metadatas"][0] or []
    distances = results["distances"][0] or []

    print("\n========== SEARCH RESULTS ==========")

    for i, document in enumerate(documents):

        metadata = metadatas[i]

        print(f"\nResult {i + 1}")
        print("Paper ID:", metadata.get("paper_id", "Unknown"))
        print("Source:", metadata.get("source_file", "Unknown"))
        print("Distance Score:", round(distances[i], 4))

        print("\nResearch Content:")
        print(document[:1000])

        print("\n" + "-" * 60)

    return results


# =====================================
# 4. MAIN PROGRAM
# =====================================

if __name__ == "__main__":

    print("\n================================")
    print("   SCIENTIFIC SEMANTIC SEARCH")
    print("================================")

    while True:

        query = input(
            "\nEnter research query (or type exit): "
        )

        if query.lower().strip() == "exit":
            print("Search system closed.")
            break

        if not query.strip():
            print("Please enter a valid query.")
            continue

        try:
            search_research_papers(query)

        except Exception as error:
            print("Error:", error)