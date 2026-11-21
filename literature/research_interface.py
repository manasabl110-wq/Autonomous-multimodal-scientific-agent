import chromadb
from sentence_transformers import SentenceTransformer


# Load embedding model
print("Loading research embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# Connect to ChromaDB
client = chromadb.PersistentClient(path="data/chroma_db")
collection = client.get_collection(name="research_papers")


def get_research_evidence(query, top_k=5):
    """
    Retrieve relevant research evidence for another AI agent.
    """

    if not query or not query.strip():
        raise ValueError("Research query cannot be empty.")

    query_embedding = model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )

    evidence = []

    for i, document in enumerate(results["documents"][0]):
        metadata = results["metadatas"][0][i] or {}

        evidence.append({
            "result_number": i + 1,
            "chunk_id": results["ids"][0][i],
            "paper_id": metadata.get("paper_id", "Unknown"),
            "source_file": metadata.get("source_file", "Unknown"),
            "chunk_number": metadata.get("chunk_number", "Unknown"),
            "distance_score": results["distances"][0][i],
            "research_content": document
        })

    return {
        "research_query": query,
        "total_results": len(evidence),
        "research_evidence": evidence
    }


if __name__ == "__main__":

    print("\n=== RESEARCH INTERFACE TEST ===")

    question = input("Enter research question: ")

    try:
        response = get_research_evidence(question)

        print("\nResearch retrieval successful!")
        print("Total results:", response["total_results"])

        for item in response["research_evidence"]:
            print("\nPaper ID:", item["paper_id"])
            print("Distance:", item["distance_score"])
            print("Content:", item["research_content"][:300])

    except Exception as error:
        print("Error:", error)
