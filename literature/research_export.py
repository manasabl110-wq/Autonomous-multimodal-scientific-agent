import os
import json
from datetime import datetime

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
# 3. RETRIEVE RESEARCH EVIDENCE
# =====================================

def retrieve_research(query, top_k=5):

    print("\nRetrieving research evidence...")

    query_embedding = model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    evidence = []

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]
    ids = results["ids"][0]

    for i in range(len(documents)):

        metadata = metadatas[i] or {}

        record = {
            "result_number": i + 1,
            "chunk_id": ids[i],
            "paper_id": metadata.get("paper_id", "Unknown"),
            "source_file": metadata.get("source_file", "Unknown"),
            "chunk_number": metadata.get("chunk_number", "Unknown"),
            "distance_score": distances[i],
            "research_content": documents[i]
        }

        evidence.append(record)

    return evidence


# =====================================
# 4. SAVE RESEARCH EVIDENCE AS JSON
# =====================================

def export_research(query, evidence):

    output_folder = "data/research_exports"

    os.makedirs(output_folder, exist_ok=True)

    export_data = {
        "research_query": query,
        "total_results": len(evidence),
        "generated_at": datetime.now().isoformat(),
        "research_evidence": evidence
    }

    filename = "research_evidence.json"

    filepath = os.path.join(
        output_folder,
        filename
    )

    with open(filepath, "w", encoding="utf-8") as file:

        json.dump(
            export_data,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nResearch evidence exported successfully!")

    print("File location:", filepath)


# =====================================
# 5. MAIN PROGRAM
# =====================================

if __name__ == "__main__":

    print("\n================================")
    print("   RESEARCH EVIDENCE EXPORT")
    print("================================")

    while True:

        query = input(
            "\nEnter research question (or exit): "
        )

        if query.lower().strip() == "exit":

            print("Export system closed.")

            break

        if not query.strip():

            print("Please enter a valid question.")

            continue

        try:

            evidence = retrieve_research(query)

            export_research(query, evidence)

            print("\nTotal research chunks:", len(evidence))

        except Exception as error:

            print("\nError:", error)