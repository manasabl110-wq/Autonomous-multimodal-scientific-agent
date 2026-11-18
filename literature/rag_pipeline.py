import os
import time
import chromadb

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from google import genai


# =====================================
# 1. LOAD GEMINI API KEY
# =====================================

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("Gemini API key not found in .env file!")


# =====================================
# 2. INITIALIZE GEMINI
# =====================================

client = genai.Client(api_key=API_KEY)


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
    name="research_papers"
)


# =====================================
# 5. RETRIEVE RELEVANT CONTEXT
# =====================================

def retrieve_context(question):

    question_embedding = model.encode(question).tolist()

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=5
    )

    documents = results["documents"][0]

    context = "\n\n".join(documents)

    return context


# =====================================
# 6. GENERATE ANSWER USING GEMINI
# =====================================

def generate_answer(question):

    print("\nRetrieving relevant research papers...")

    context = retrieve_context(question)

    if not context.strip():
        print("No relevant research context found.")
        return

    prompt = f"""
You are an intelligent scientific research assistant.

Answer the question using the research context provided below.

If the answer is not available in the context,
clearly mention that sufficient information is not available.

RESEARCH CONTEXT:

{context}

USER QUESTION:

{question}

Provide a clear and informative answer.
"""

    print("Generating answer using Gemini...")

    for attempt in range(3):

        try:

            interaction = client.interactions.create(
                model="gemini-3.8-flash",
                input=prompt
            )

            print("\n========== RAG ANSWER ==========")

            print(interaction.output_text)

            return

        except Exception as error:

            error_message = str(error)

            # Handle temporary server overload
            if "503" in error_message and attempt < 2:

                wait_time = 10 * (attempt + 1)

                print(
                    f"Gemini is busy. Retrying in {wait_time} seconds..."
                )

                time.sleep(wait_time)

            # Handle API quota exhaustion
            elif "429" in error_message:

                print("\nGemini API daily quota exceeded.")

                print("\n========== RETRIEVED RESEARCH CONTEXT ==========")

                print(context)

                print("\nAnswer displayed using retrieved research passages.")

                return

            else:

                print("\nGemini API Error:", error_message)

                return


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
