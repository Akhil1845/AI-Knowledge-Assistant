
from question_generator import generate_questions

import hashlib

file_name = "DL_HACO2.pdf"
file_type = "PDF"

document_id = hashlib.sha256(
    (file_type + ":" + file_name).encode("utf-8")
).hexdigest()

questions = generate_questions(document_id)

print("\nGENERATED QUESTIONS:\n")

print(questions)
