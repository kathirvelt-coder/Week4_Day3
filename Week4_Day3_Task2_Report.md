# Week 4 – Day 3: RAG Failure Analysis and Context Strategy

## 1. Objective

The objective of this task was to evaluate a Retrieval-Augmented Generation (RAG) system using an employee handbook, identify retrieval and generation failures, and compare Full Document prompting with RAG.

**Technology used:**
- Python
- Ollama (`qwen2.5:3b`)
- ChromaDB
- Sentence Transformers (`all-MiniLM-L6-v2`)
- Tesseract OCR
- PyMuPDF

## 2. RAG Failure Analysis

I tested the RAG application using questions from the Amrita University Employee Handbook.

The following table contains 10 wrong or weak-answer cases identified during testing.

| No. | Question / Issue | What went wrong | Failure type | Suggested fix |
|---|---|---|---|---|
| 1 | What documents are maintained in an employee's personal file? | The model incorrectly included medical records as ordinary personal-file documents, although the handbook says medical records are kept separately. | Generation failure | Improve the prompt to distinguish ordinary personnel records from confidential medical records. |
| 2 | What should an employee do when arriving late or being absent? | The model combined the late-attendance procedure with the separate three-day absence rule. | Generation failure | Retrieve and explain late attendance and extended absence as separate policies. |
| 3 | Can an employee receive medical leave without a medical certificate? | The relevant policy was retrieved, but the model responded that it did not know. | Generation failure | Improve context-grounded answer instructions and require the model to use explicit evidence in retrieved chunks. |
| 4 | Can an employee change their working hours? | The model inferred that employees could change their hours under special circumstances, although the handbook says to consult the reporting head. | Generation failure | Add instructions against unsupported conclusions and require direct policy evidence. |
| 5 | How should an employee raise a workplace complaint? | The answer mixed the general complaint process with the separate procedure for conduct violations. | Generation failure | Separate general complaints from Standards of Conduct violations in the retrieved context and prompt. |
| 6 | What documents are required when joining the university? | The relevant joining-document section was not retrieved, so the model returned "I don't know." | Retrieval failure | Improve chunk boundaries, metadata filtering and retrieval ranking for joining-document questions. |
| 7 | What are the eligibility conditions for winter and summer vacation leave? | The answer included the leave allocation but omitted the joining-date eligibility conditions. | Generation failure | Require the model to include all conditions, exceptions and dates stated in the retrieved policy. |
| 8 | What is the procedure and notice period for reporting an employee's absence? | Relevant absence-policy chunks were retrieved, but the model failed to combine the available information. | Generation failure | Improve multi-chunk synthesis and instruct the model to distinguish stated rules from information not specified. |
| 9 | What steps should an employee follow when reporting workplace harassment? | The response gave a general complaint route but did not clearly explain the specific conduct-violation reporting procedure. | Weak generation / possible retrieval failure | Retrieve the complete conduct-violation reporting section and keep it separate from the general complaint procedure. |
| 10 | What is the procedure for reporting a violation of university standards of conduct? | The retrieved context did not contain the complete reporting instructions. The model substituted the general complaint process. | Retrieval and generation failure | Improve retrieval to include the complete reporting procedure and prevent the model from substituting unrelated policy instructions. |

### Failure analysis summary

**Retrieval failure:** The system does not retrieve the correct or complete information needed to answer the question.

**Generation failure:** The correct information is available in the retrieved context, but the LLM produces an incorrect, incomplete or unsupported answer.

**Improvements implemented or recommended:**
1. Use OCR to improve extraction from scanned or incorrectly encoded PDFs.
2. Use page-aware chunking to preserve document structure.
3. Improve chunk size and overlap.
4. Retrieve multiple relevant chunks when a question requires information from different sections.
5. Improve the system prompt to prevent unsupported assumptions.
6. Test questions against the original handbook rather than judging answers only by similarity scores.

## 3. Full Document vs RAG Experiment

### Experiment setup

To satisfy the under-20-page document requirement, I extracted original pages 10–17 from the 25-page employee handbook.

- Short document: 8 pages
- OCR-extracted text: `data/hr_policy_short_ocr.txt`
- Total document chunks: 44
- Embedding model: `all-MiniLM-L6-v2`
- LLM: `qwen2.5:3b`
- RAG top-k: 3
- Temperature: 0

Both approaches were tested using the same five questions and the same LLM.

### Five test questions

1. Who conducts New Employee Orientation?
2. What are the normal office hours?
3. What happens if an employee is absent for three consecutive days without notifying superiors or HR?
4. How should an employee raise a general workplace complaint?
5. Does the confidentiality obligation continue after employment ends?

### Accuracy comparison

| Question | Full Document | RAG |
|---|---|---|
| New Employee Orientation | Partial | Correct |
| Normal office hours | Incorrect | Correct |
| Three-day absence rule | Incorrect | Correct |
| General workplace complaint | Correct | Correct |
| Confidentiality after employment | Incorrect | Correct |
| **Strict score** | **2/5** | **5/5** |

Full Document Q1 identified the HR department broadly, but did not give the precise answer that an HR representative conducts the orientation. Therefore, it was treated as partial rather than fully correct.

### Performance comparison

| Metric | Full Document | RAG |
|---|---:|---:|
| Execution time | 287.87 seconds | 159.63 seconds |
| Input tokens | 2,050 | 1,931 |
| Output tokens | 321 | 158 |
| Total tokens | 2,371 | 2,089 |
| Accuracy | 2/5 strict | 5/5 |

### Observations

- RAG answered all five questions correctly.
- Full Document prompting produced three incorrect answers and one partially correct answer.
- RAG was approximately 44.5% faster in this experiment.
- RAG used approximately 11.9% fewer total tokens.
- RAG supplied more targeted context instead of relying on the model to identify the relevant information from the entire document.

These results apply to this particular experiment and do not guarantee that RAG will always be faster or more accurate.

## 4. When to Use Full Document vs RAG

### Use Full Document when:
- The document is short.
- The entire document fits comfortably within the model's context window.
- The question requires information from different parts of the document.
- A simple implementation is preferred.

### Use RAG when:
- Documents are large or numerous.
- Users ask specific questions about particular sections.
- Retrieving relevant information is more efficient than passing the entire document.
- The application needs scalable document search.

## 5. Cost Consideration

This experiment used a locally running Ollama model.

There was no per-token API charge. Input and output token counts were measured as a proxy for context usage and potential cloud API costs.

Local hardware and electricity costs were not included.

## 6. Final Conclusion

This experiment demonstrated that RAG can provide more accurate and efficient answers for targeted questions about documents.

In the eight-page handbook experiment, RAG achieved 5/5 correct answers compared with 2/5 strictly correct answers using Full Document prompting.

The failure analysis also demonstrated that RAG quality depends on both retrieval and generation. Retrieving the correct information is not enough if the LLM misunderstands, combines or invents policy details.

Therefore, a reliable RAG application needs good document extraction, appropriate chunking, relevant retrieval, clear prompts and continuous evaluation using a test dataset.

**Final recommendation:** Use Full Document prompting for short documents when the entire content fits comfortably in context. Use RAG for large documents and document collections where targeted retrieval improves relevance and scalability.
