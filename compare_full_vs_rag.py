
import re
import json
import time
import ollama
import chromadb

from sentence_transformers import SentenceTransformer

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

MODEL_NAME = "qwen2.5:3b"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

OCR_FILE = "data/hr_policy_short_ocr.txt"
CHROMA_PATH = "./chroma_db_short"

TOP_K = 3

QUESTIONS = [
    "Who conducts New Employee Orientation?",
    "What are the normal office hours?",
    "What happens if an employee is absent for 3 consecutive days without notifying superiors or HR?",
    "How should an employee raise a general workplace complaint?",
    "Does the confidentiality obligation continue after employment ends?"
]

SYSTEM_PROMPT = """
You are an HR policy assistant.

Answer all five questions using ONLY the supplied handbook context.

Rules:
1. Do not use outside knowledge.
2. Do not invent information.
3. If the context does not contain the answer, say "I don't know."
4. Give concise, accurate answers.
5. Keep each answer under its correct question number.
"""


# --------------------------------------------------
# LOAD OCR DOCUMENT
# --------------------------------------------------

print("\nLoading OCR document...")

with open(OCR_FILE, "r", encoding="utf-8") as file:
    full_text = file.read()

print("Document characters:", len(full_text))


# --------------------------------------------------
# SPLIT DOCUMENT INTO PAGE-AWARE CHUNKS
# --------------------------------------------------

pages = re.split(r"===== ORIGINAL PAGE (\d+) =====", full_text)

page_documents = []

for index in range(1, len(pages), 2):
    page_number = int(pages[index])
    page_text = pages[index + 1].strip()

    if page_text:
        page_documents.append((page_number, page_text))

chunks = []
metadatas = []

for page_number, page_text in page_documents:
    start = 0

    while start < len(page_text):
        chunk = page_text[start:start + 512]

        if chunk.strip():
            chunks.append(chunk)
            metadatas.append({
                "source": "hr_policy_short.pdf",
                "page": page_number
            })

        start += 512 - 50

print("Pages loaded:", len(page_documents))
print("Total chunks:", len(chunks))


# --------------------------------------------------
# CREATE SHORT DOCUMENT CHROMA DATABASE
# --------------------------------------------------

print("\nLoading embedding model...")

embedding_model = SentenceTransformer(EMBEDDING_MODEL)

print("\nCreating short-document Chroma database...")

client = chromadb.PersistentClient(path=CHROMA_PATH)

try:
    client.delete_collection("hr_policy_short_collection")
except Exception:
    pass

collection = client.create_collection(
    name="hr_policy_short_collection",
    metadata={"hnsw:space": "cosine"}
)

embeddings = embedding_model.encode(
    chunks,
    show_progress_bar=True
).tolist()

ids = [f"short_chunk_{i}" for i in range(len(chunks))]

collection.add(
    ids=ids,
    documents=chunks,
    embeddings=embeddings,
    metadatas=metadatas
)

print("Chroma database created!")
print("Stored chunks:", collection.count())


# --------------------------------------------------
# PREPARE FULL DOCUMENT CONTEXT
# --------------------------------------------------

full_context = full_text


# --------------------------------------------------
# PREPARE RAG CONTEXT
# --------------------------------------------------

def retrieve_context(question):
    query_embedding = embedding_model.encode(question).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=TOP_K
    )

    retrieved_context = []

    for document, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        retrieved_context.append(
            f"Source page: {metadata['page']}\n"
            f"Distance: {distance:.4f}\n"
            f"{document}"
        )

    return "\n\n".join(retrieved_context)


# --------------------------------------------------
# GENERATE ANSWERS
# --------------------------------------------------

def ask_model(context, method_name):

    questions_text = "\n".join(
        f"Q{i + 1}. {question}"
        for i, question in enumerate(QUESTIONS)
    )

    user_prompt = f"""
HANDBOOK CONTEXT:

{context}

QUESTIONS:

{questions_text}

Answer all five questions in numbered order.
"""

    start_time = time.perf_counter()

    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ],
        options={"temperature": 0}
    )

    elapsed_time = time.perf_counter() - start_time

    answer = response.message.content

    input_tokens = response.prompt_eval_count or 0
    output_tokens = response.eval_count or 0

    return {
        "method": method_name,
        "answer": answer,
        "time_seconds": round(elapsed_time, 2),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens
    }


# --------------------------------------------------
# RUN FULL DOCUMENT TEST
# --------------------------------------------------

print("\n" + "=" * 60)
print("FULL DOCUMENT TEST")
print("=" * 60)

full_result = ask_model(
    full_context,
    "Full Document"
)

print("\nFULL DOCUMENT ANSWERS:")
print(full_result["answer"])

print("\nFull Document Metrics:")
print("Time:", full_result["time_seconds"], "seconds")
print("Input tokens:", full_result["input_tokens"])
print("Output tokens:", full_result["output_tokens"])
print("Total tokens:", full_result["total_tokens"])


# --------------------------------------------------
# RUN RAG TEST
# --------------------------------------------------

print("\n" + "=" * 60)
print("RAG TEST")
print("=" * 60)

rag_context_parts = []

for i, question in enumerate(QUESTIONS, start=1):
    print(f"Retrieving context for question {i}...")

    retrieved = retrieve_context(question)

    rag_context_parts.append(
        f"CONTEXT FOR QUESTION {i}:\n{retrieved}"
    )

rag_context = "\n\n".join(rag_context_parts)

rag_result = ask_model(
    rag_context,
    "RAG"
)

print("\nRAG ANSWERS:")
print(rag_result["answer"])

print("\nRAG Metrics:")
print("Time:", rag_result["time_seconds"], "seconds")
print("Input tokens:", rag_result["input_tokens"])
print("Output tokens:", rag_result["output_tokens"])
print("Total tokens:", rag_result["total_tokens"])


# --------------------------------------------------
# COMPARISON SUMMARY
# --------------------------------------------------

print("\n" + "=" * 60)
print("FULL DOCUMENT VS RAG COMPARISON")
print("=" * 60)

print(f"{'Metric':<22}{'Full Document':<20}{'RAG':<20}")

print("-" * 62)

print(
    f"{'Time (seconds)':<22}"
    f"{full_result['time_seconds']:<20}"
    f"{rag_result['time_seconds']:<20}"
)

print(
    f"{'Input tokens':<22}"
    f"{full_result['input_tokens']:<20}"
    f"{rag_result['input_tokens']:<20}"
)

print(
    f"{'Output tokens':<22}"
    f"{full_result['output_tokens']:<20}"
    f"{rag_result['output_tokens']:<20}"
)

print(
    f"{'Total tokens':<22}"
    f"{full_result['total_tokens']:<20}"
    f"{rag_result['total_tokens']:<20}"
)

# Save results for later accuracy evaluation
with open("comparison_results.json", "w", encoding="utf-8") as file:
    json.dump(
        {
            "questions": QUESTIONS,
            "full_document": full_result,
            "rag": rag_result
        },
        file,
        indent=4,
        ensure_ascii=False
    )

print("\nResults saved to comparison_results.json")
print("Comparison completed!")
