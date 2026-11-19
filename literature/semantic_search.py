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
    name="research_papers"
)


# =====================================
# 3. SEMANTIC SEARCH FUNCTION
# =====================================

def search_research_papers(query, top_k=5):

    print("\nSearching relevant research papers...")

    query_embedding = model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    print("\n========== SEARCH RESULTS ==========")

    for i, document in enumerate(documents):

        metadata = metadatas[i]

        print(f"\nResult {i + 1}")

        print("Paper ID:", metadata.get("paper_id", "Unknown"))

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
