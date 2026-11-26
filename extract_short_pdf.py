
from pdf2image import convert_from_path
import pytesseract

PDF_PATH = "data/hr_policy_short.pdf"
OUTPUT_PATH = "data/hr_policy_short_ocr.txt"

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

POPPLER_PATH = (
    r"C:\Users\LENOVO\Downloads\Release-26.09.0-0"
    r"\poppler-26.09.0\Library\bin"
)

print("Converting PDF pages to images...")

images = convert_from_path(
    PDF_PATH,
    dpi=300,
    poppler_path=POPPLER_PATH
)

print("Total pages:", len(images))

with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
    for page_number, image in enumerate(images, start=10):
        print(f"Extracting original page {page_number}...")

        text = pytesseract.image_to_string(image, lang="eng")

        file.write(f"\n\n===== ORIGINAL PAGE {page_number} =====\n\n")
        file.write(text)

print("\nOCR extraction completed!")
print("Saved at:", OUTPUT_PATH)
