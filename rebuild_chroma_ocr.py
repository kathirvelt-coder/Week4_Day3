
import re
import shutil
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# File paths
OCR_PATH = Path("data/hr_policy_ocr.txt")
DB_PATH = "./chroma_db_ocr"

COLLECTION_NAME = "hr_policy_ocr_collection"


def load_ocr_pages():
    print("Loading OCR text...")

    if not OCR_PATH.exists():
        raise FileNotFoundError(f"OCR file not found: {OCR_PATH}")

    ocr_text = OCR_PATH.read_text(encoding="utf-8")

    # Split the OCR text using page markers
    page_sections = re.split(
        r"===== PAGE (\d+) =====",
        ocr_text
    )

    documents = []

    for i in range(1, len(page_sections), 2):
        page_number = int(page_sections[i])
        page_text = page_sections[i + 1].strip()

        if page_text:
            documents.append(
                Document(
                    page_content=page_text,
                    metadata={
                        "source": "hr_policy.pdf",
                        "page": page_number
                    }
                )
            )

    print(f"Pages loaded: {len(documents)}")

    return documents


def create_chunks(documents):
    print("\nSplitting documents into chunks...")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=512,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(documents)

    print(f"Total chunks created: {len(chunks)}")

    return chunks


def create_chroma_database(chunks):
    print("\nLoading embedding model...")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    print("\nCreating Chroma database...")

    # Delete only the OCR database before rebuilding
    if Path(DB_PATH).exists():
        shutil.rmtree(DB_PATH)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=DB_PATH
    )

    print("\nDatabase created successfully!")
    print(f"Stored chunks: {vectorstore._collection.count()}")
    print(f"Database location: {DB_PATH}")

    print("\nSample chunks:")

    for i, chunk in enumerate(chunks[:3], start=1):
        print(f"\nCHUNK {i}")
        print(f"Page: {chunk.metadata['page']}")
        print(f"Source: {chunk.metadata['source']}")
        print(f"Content: {chunk.page_content[:500]}")


def main():
    documents = load_ocr_pages()

    if not documents:
        print("No pages were extracted. Check the OCR text file.")
        return

    chunks = create_chunks(documents)

    if not chunks:
        print("No chunks were created.")
        return

    create_chroma_database(chunks)


if __name__ == "__main__":
    main()
