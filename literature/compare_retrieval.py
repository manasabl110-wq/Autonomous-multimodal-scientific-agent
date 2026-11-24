import chromadb
from sentence_transformers import SentenceTransformer

print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

query = "What are the major challenges and limitations of machine learning?"
embedding = model.encode(query).tolist()

client = chromadb.PersistentClient(path="data/chroma_db")

l2 = client.get_collection("research_papers")
cosine = client.get_collection("research_papers_cosine")

a = l2.query(query_embeddings=[embedding], n_results=5)
b = cosine.query(query_embeddings=[embedding], n_results=5)

print("\nL2 Retrieval:")
for i, item in enumerate(a["ids"][0]):
    print(i + 1, item, "Distance:", round(a["distances"][0][i], 4))

print("\nCosine Retrieval:")
for i, item in enumerate(b["ids"][0]):
    print(i + 1, item, "Distance:", round(b["distances"][0][i], 4))

print("\nSame ranking:", a["ids"][0] == b["ids"][0])