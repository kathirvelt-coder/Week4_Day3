
import time
import ollama
import chromadb
from sentence_transformers import SentenceTransformer


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "qwen2.5:3b"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

DB_PATH = "./chroma_db_ocr"
COLLECTION_NAME = "hr_policy_ocr_collection"

TOP_K = 5
OUTPUT_FILE = "failure_output_27.txt"


# ============================================================
# 27 TEST QUESTIONS
# ============================================================

questions = [
    "What steps must an employee follow when reporting a workplace harassment incident?",
    "What happens if an employee shares confidential university information with an outsider?",
    "What are the conditions for taking maternity leave, including required documents?",
    "What is the procedure for reporting a violation of university standards of conduct?"
]

# ============================================================
# LOAD EMBEDDING MODEL AND CHROMA DATABASE
# ============================================================

print("\nLoading embedding model...")

embedding_model = SentenceTransformer(EMBEDDING_MODEL)

print("Embedding model loaded successfully!")


print("\nConnecting to Chroma database...")

client = chromadb.PersistentClient(path=DB_PATH)

collection = client.get_collection(name=COLLECTION_NAME)

print("Chroma collection loaded successfully!")
print("Total stored chunks:", collection.count())


# ============================================================
# RAG RETRIEVAL FUNCTION
# ============================================================

def retrieve(query, k=TOP_K):

    query_embedding = embedding_model.encode(
        query,
        convert_to_numpy=True
    )

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=k,
        include=["documents", "metadatas", "distances"]
    )

    retrieved_chunks = []

    for i in range(len(results["documents"][0])):

        chunk = {
            "content": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i]
        }

        retrieved_chunks.append(chunk)

    return retrieved_chunks


# ============================================================
# LLM ANSWER GENERATION FUNCTION
# ============================================================

def generate_answer(question, retrieved_chunks):

    context_parts = []

    for chunk in retrieved_chunks:

        page = chunk["metadata"].get("page", "Unknown")

        content = chunk["content"]

        context_parts.append(
            f"Page {page}:\n{content}"
        )

    context = "\n\n".join(context_parts)

    system_prompt = """
You are an assistant that answers questions using an employee handbook.

Rules:
1. Answer only using the supplied context.
2. Do not use outside knowledge.
3. If the answer is clearly available in the context,
   answer directly and accurately.
4. If the context does not contain the answer,
   respond exactly: I don't know.
5. Do not invent information.
6. Keep the answer clear and concise.
"""

    user_prompt = f"""
CONTEXT:

{context}

QUESTION:

{question}

Answer using only the context above.
"""

    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        options={
            "temperature": 0
        }
    )

    return response["message"]["content"].strip()


# ============================================================
# RUN FAILURE ANALYSIS
# ============================================================

def run_failure_analysis():

    print("\n" + "=" * 70)
    print(f"RAG FAILURE ANALYSIS - {len(questions)} QUESTIONS")   
    print("=" * 70)

    for index, question in enumerate(questions, start=1):

        print("\n" + "=" * 70)
        print(f"QUESTION {index}")
        print("=" * 70)

        print(question)

        start_time = time.perf_counter()

        try:

            # Retrieve relevant chunks
            retrieved_chunks = retrieve(question)

            print("\nRETRIEVED CHUNKS:\n")

            for result_index, chunk in enumerate(
                retrieved_chunks,
                start=1
            ):

                page = chunk["metadata"].get(
                    "page",
                    "Unknown"
                )

                print(f"Result {result_index}")
                print(f"Page: {page}")
                print(f"Distance score: {chunk['distance']:.4f}")
                print("Content:")
                print(chunk["content"])
                print()

            # Generate answer
            answer = generate_answer(
                question,
                retrieved_chunks
            )

            print("GENERATED ANSWER:")
            print(answer)

        except Exception as error:

            print("ERROR:")
            print(str(error))

        execution_time = time.perf_counter() - start_time

        print(f"\nExecution time: {execution_time:.2f} seconds")

        print("-" * 70)

    print("\nAnalysis completed!")
    print(f"Results saved to {OUTPUT_FILE}")


# ============================================================
# SAVE OUTPUT TO FILE AND DISPLAY IN TERMINAL
# ============================================================

class Tee:

    def __init__(self, *streams):
        self.streams = streams

    def write(self, message):
        for stream in self.streams:
            stream.write(message)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


if __name__ == "__main__":

    import sys

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as output_file:

        original_stdout = sys.stdout

        sys.stdout = Tee(
            original_stdout,
            output_file
        )

        try:
            run_failure_analysis()

        finally:
            sys.stdout = original_stdout
