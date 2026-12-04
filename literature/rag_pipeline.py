import os
import chromadb

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from groq import Groq


# =====================================
# 1. LOAD ENVIRONMENT VARIABLES
# =====================================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("Groq API key not found in .env file!")


# =====================================
# 2. INITIALIZE GROQ
# =====================================

client = Groq(api_key=GROQ_API_KEY)


# =====================================
# 3. LOAD EMBEDDING MODEL
# =====================================

print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")


# =====================================
# 4. CONNECT TO CHROMADB
# =====================================

db_client = chromadb.PersistentClient(
    path="data/chroma_db"
)

collection = db_client.get_collection(
    name="research_papers_cosine"
)


# =====================================
# 5. RETRIEVE RELEVANT DOCUMENTS
# =====================================

def retrieve_context(question):

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Research question cannot be empty.")

    total_records = collection.count()

    if total_records == 0:
        return [], []

    question_embedding = model.encode(question).tolist()

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=min(5, total_records),
        include=["documents", "metadatas"]
    )

    documents = results["documents"][0] or []
    metadatas = results["metadatas"][0] or []

    return documents, metadatas


# =====================================
# 6. GENERATE ANSWER USING GROQ
# =====================================

def generate_answer(question):

    print("\nRetrieving relevant research papers...")

    documents, metadatas = retrieve_context(question)

    if not documents:
        print("No relevant research papers found.")
        return

    context = "\n\n".join(documents)

    print("\nRetrieved", len(documents), "research chunks.")

    prompt = f"""
You are an intelligent scientific research assistant.

Answer the question using only the research context below.

If sufficient information is unavailable,
clearly mention that.

RESEARCH CONTEXT:

{context}

USER QUESTION:

{question}

Provide a clear, accurate and informative answer.
"""

    print("\nGenerating answer using Groq AI...")

    try:

        response = client.chat.completions.create(
            model="openai/gpt-oss-120b",

            messages=[
                {
                    "role": "system",
                    "content": "You are a scientific research assistant."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],

            temperature=0.3,
            max_tokens=1024
        )

        answer = response.choices[0].message.content

        print("\n========== RAG ANSWER ==========")

        print(answer)

        print("\n========== SOURCE PAPERS ==========")

        for index, metadata in enumerate(metadatas, start=1):

            paper_id = metadata.get("paper_id", "Unknown")
            source_file = metadata.get("source_file", "Unknown")
            chunk_number = metadata.get("chunk_number", "Unknown")

            print(f"\nResult {index}")
            print("Paper ID:", paper_id)
            print("Source:", source_file)
            print("Chunk Number:", chunk_number)

    except Exception as error:

        print("\nGroq API Error:", error)


# =====================================
# 7. MAIN PROGRAM
# =====================================

if __name__ == "__main__":

    print("\n================================")
    print("       SCIENTIFIC RAG SYSTEM")
    print("================================")

    while True:

        question = input(
            "\nEnter research question (or type exit): "
        )

        if question.lower().strip() == "exit":

            print("RAG system closed.")
            break

        if not question.strip():

            print("Please enter a valid question.")
            continue

        try:

            generate_answer(question)

        except Exception as error:

            print("\nError:", error)