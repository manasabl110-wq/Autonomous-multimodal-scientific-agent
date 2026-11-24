import chromadb

from sentence_transformers import SentenceTransformer

from literature.research_validation import validate_evidence


print("Loading research embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")



client = chromadb.PersistentClient(
    path="data/chroma_db"
)

collection = client.get_collection(
    name="research_papers_cosine"
)


def get_research_evidence(query, top_k=5):

    """
    Retrieve and validate research evidence.
    """

    if not isinstance(query, str) or not query.strip():

        raise ValueError(
            "Research query cannot be empty."
        )

    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k < 1
    ):

        raise ValueError(
            "top_k must be a positive integer."
        )

    total_records = collection.count()

    if total_records == 0:

        return {

            "research_query": query,

            "total_results": 0,

            "research_evidence": [],

            "validation": validate_evidence([])

        }

    top_k = min(top_k, total_records)

    query_embedding = model.encode(
        query
    ).tolist()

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

    documents = results["documents"][0] or []

    metadatas = results["metadatas"][0] or []

    distances = results["distances"][0] or []

    ids = results["ids"][0] or []

    for i, document in enumerate(documents):

        metadata = metadatas[i] or {}

        evidence.append({

            "result_number": i + 1,

            "chunk_id": ids[i],

            "paper_id": metadata.get(
                "paper_id",
                "Unknown"
            ),

            "source_file": metadata.get(
                "source_file",
                "Unknown"
            ),

            "chunk_number": metadata.get(
                "chunk_number",
                "Unknown"
            ),

            "distance_score": distances[i],

            "research_content": document

        })

    validation = validate_evidence(evidence)

    return {

        "research_query": query,

        "total_results": len(evidence),

        "research_evidence": evidence,

        "validation": validation

    }


if __name__ == "__main__":

    print("\n=== RESEARCH INTERFACE TEST ===")

    question = input(
        "Enter research question: "
    )

    try:

        response = get_research_evidence(question)

        print("\nResearch retrieval successful!")

        print(
            "Total results:",
            response["total_results"]
        )

        print(
            "Evidence validation:",
            response["validation"]["valid"]
        )

        for item in response["research_evidence"]:

            print("\nPaper ID:", item["paper_id"])

            print("Chunk ID:", item["chunk_id"])

            print("Chunk Number:", item["chunk_number"])

            print("Distance:", item["distance_score"])

            print(
                "Content:",
                item["research_content"][:300]
            )

    except Exception as error:

        print("Error:", error)