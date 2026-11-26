
from pathlib import Path
import pytesseract
from pdf2image import convert_from_path

# File paths
PDF_PATH = Path("data/hr_policy.pdf")
OUTPUT_PATH = Path("data/hr_policy_ocr.txt")

# Tesseract executable
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

# Poppler executable folder
POPPLER_PATH = (
    r"C:\Users\LENOVO\Downloads\Release-26.09.0-0"
    r"\poppler-26.09.0\Library\bin"
)

def extract_pdf_text():
    if not PDF_PATH.exists():
        print(f"PDF not found: {PDF_PATH}")
        return

    print("Converting PDF pages into images...")

    images = convert_from_path(
        str(PDF_PATH),
        dpi=250,
        poppler_path=POPPLER_PATH
    )

    print(f"Total pages: {len(images)}")
    all_text = []

    for page_number, image in enumerate(images, start=1):
        print(f"Extracting page {page_number}...")

        text = pytesseract.image_to_string(
            image,
            lang="eng"
        )

        all_text.append(
            f"\n\n===== PAGE {page_number} =====\n{text}"
        )

    OUTPUT_PATH.write_text(
        "\n".join(all_text),
        encoding="utf-8"
    )

    print("\nOCR extraction completed!")
    print(f"Saved to: {OUTPUT_PATH}")

    print("\nFirst page preview:")
    print(all_text[0][:1500])


if __name__ == "__main__":
    extract_pdf_text()

