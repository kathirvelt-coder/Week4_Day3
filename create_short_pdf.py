
import pymupdf

input_pdf = "data/hr_policy.pdf"
output_pdf = "data/hr_policy_short.pdf"

# Open the original PDF
doc = pymupdf.open(input_pdf)

# Extract original pages 10 to 17
# Python uses zero-based indexing, so pages 9 to 16
short_doc = pymupdf.open()
short_doc.insert_pdf(doc, from_page=9, to_page=16)

# Save the shorter PDF
short_doc.save(output_pdf)

print("Short PDF created successfully!")
print("Original pages extracted: 10 to 17")
print("Total pages:", short_doc.page_count)
print("Saved at:", output_pdf)

doc.close()
short_doc.close()
