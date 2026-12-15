
from document_summarizer import summarize_document

import hashlib

file_name = "DL_HACO2.pdf"

file_type = "PDF"

document_id = hashlib.sha256(
    (file_type + ":" + file_name).encode("utf-8")
).hexdigest()

summary = summarize_document(document_id)

print("\nDOCUMENT SUMMARY:\n")

print(summary)
