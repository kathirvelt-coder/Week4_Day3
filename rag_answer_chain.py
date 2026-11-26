
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import ollama


# ============================================================
# CONFIGURATION
# ============================================================

DB_PATH = "./chroma_db_ocr"
COLLECTION_NAME = "hr_policy_ocr_collection"

MODEL_NAME = "qwen2.5:3b"

TOP_K = 5

REFUSAL_TEXT = "I don't know."


# ============================================================
# SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = """
You are a helpful assistant answering questions about the
Amrita University Employee Handbook.

Follow these instructions carefully:

1. Read the complete supplied context before answering.
2. Answer ONLY using information from the supplied context.
3. If relevant information is present, you MUST answer.
4. Do not refuse when the answer is clearly available.
5. Information may be spread across multiple chunks.
   Read all chunks before deciding.
6. Use simple and clear English.
7. Never invent facts or use outside knowledge.
8. If the answer is genuinely not available in the context,
   respond exactly: I don't know.
9. Mention the page number or numbers that support your answer.

Important:
- A heading followed by relevant policy details is valid evidence.
- Use the actual policy details from the context.
- Do not confuse unrelated information with the answer.
"""


# ============================================================
# LOAD CHROMA DATABASE
# ============================================================

def load_vectorstore():

    print("Loading embedding model...")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=DB_PATH,
        embedding_function=embeddings
    )

    print("Chroma database loaded successfully!")
    print("Total stored chunks:", vectorstore._collection.count())

    return vectorstore


# ============================================================
# RETRIEVE RELEVANT DOCUMENTS
# ============================================================

def retrieve_context(vectorstore, query, k=TOP_K):

    results = vectorstore.similarity_search_with_score(
        query,
        k=k
    )

    context_parts = []

    for document, score in results:

        page = document.metadata.get("page", "Unknown")

        context_parts.append(
            f"""
SOURCE PAGE: {page}

CONTENT:
{document.page_content}
"""
        )

    context = "\n\n".join(context_parts)

    return context


# ============================================================
# ASK THE RAG SYSTEM
# ============================================================

def ask_rag(vectorstore, query):

    context = retrieve_context(
        vectorstore,
        query,
        TOP_K
    )

    if not context.strip():
        return REFUSAL_TEXT

    user_prompt = f"""
Answer this question using the supplied employee handbook context.

QUESTION:
{query}

HANDBOOK CONTEXT:
{context}

Instructions:
- Read all the supplied context.
- Find the information that directly answers the question.
- If the answer is available, provide a clear answer.
- Include the supporting source page number.
- If the answer is genuinely missing, respond exactly:
  I don't know.
"""

    try:

        response = ollama.chat(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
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

        answer = response["message"]["content"].strip()

        if not answer:
            return REFUSAL_TEXT

        if answer.lower().strip(" .") == "i don't know":
            return REFUSAL_TEXT

        return answer

    except Exception as error:

        print("LLM Error:", error)

        return "ERROR: Unable to generate an answer."


# ============================================================
# ANSWERABLE QUESTIONS
# ============================================================

def evaluate_answerable(vectorstore):

    questions = [

        "How many casual leave days are employees eligible for per year?",

        "What responsibilities does HR have for personnel records and administration?",

        "What are the attendance and punctuality rules?",

        "What are the normal office working hours?",

        "What is the maternity leave policy?"

    ]

    print("\n")
    print("=" * 65)
    print("ANSWERABLE QUESTIONS")
    print("=" * 65)

    for index, question in enumerate(questions, start=1):

        print(f"\nQUESTION {index}:")
        print(question)

        answer = ask_rag(
            vectorstore,
            question
        )

        print("\nANSWER:")
        print(answer)

        print("-" * 65)


# ============================================================
# UNANSWERABLE QUESTIONS
# ============================================================

def evaluate_unanswerable(vectorstore):

    questions = [

        "What is the CEO's favourite food?",

        "What is the CEO's home address?",

        "What car does the HR manager drive?",

        "What is the CEO's favourite movie?",

        "What is the email address of the HR department?"

    ]

    correct_refusals = 0

    print("\n")
    print("=" * 65)
    print("UNANSWERABLE QUESTIONS")
    print("=" * 65)

    for index, question in enumerate(questions, start=1):

        print(f"\nQUESTION {index}:")
        print(question)

        answer = ask_rag(
            vectorstore,
            question
        )

        print("\nANSWER:")
        print(answer)

        if answer.strip().lower().rstrip(".") == "i don't know":

            correct_refusals += 1

            print("RESULT: CORRECT REFUSAL")

        else:

            print("RESULT: INCORRECT - MODEL SHOULD HAVE REFUSED")

        print("-" * 65)

    total_questions = len(questions)

    accuracy = (
        correct_refusals / total_questions
    ) * 100

    print("\n")
    print("=" * 65)
    print("REFUSAL EVALUATION")
    print("=" * 65)

    print(
        f"Correct refusals: {correct_refusals}/{total_questions}"
    )

    print(
        f"Refusal accuracy: {accuracy:.2f}%"
    )

    if correct_refusals >= 4:

        print("SUCCESS: Refusal requirement achieved!")

    else:

        print("FAILED: Improve the prompt and retrieval.")


# ============================================================
# MAIN FUNCTION
# ============================================================

def run_evaluation():

    print("\n")
    print("=" * 65)
    print("COMPLETE RAG ANSWER CHAIN EVALUATION")
    print("=" * 65)

    vectorstore = load_vectorstore()

    evaluate_answerable(vectorstore)

    evaluate_unanswerable(vectorstore)

    print("\n")
    print("=" * 65)
    print("RAG EVALUATION COMPLETED")
    print("=" * 65)


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":

    run_evaluation()
