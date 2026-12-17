
import ollama
import chromadb

# Connect to ChromaDB
client = chromadb.PersistentClient(
    path="chroma_db"
)

collection = client.get_collection(
    name="my_knowledge"
)


def generate_questions(document_id):

    # Get all chunks belonging to the selected document
    results = collection.get(
        where={
            "document_id": document_id
        },
        include=[
            "documents",
            "metadatas"
        ]
    )

    if not results["documents"]:
        return "No content found for this document."

    # Combine document text
    document_text = ""

    for chunk_text in results["documents"]:
        document_text += chunk_text + "\n\n"

    # Prepare prompt
    prompt = f"""
You are an educational question generation assistant.

Read the document and generate EXACTLY 10 questions.

SECTION 1: SHORT-ANSWER QUESTIONS

Generate exactly 5 questions.

For each question provide:
Question:
Answer:
Explanation:

SECTION 2: MULTIPLE-CHOICE QUESTIONS

Generate exactly 5 MCQs.

For each MCQ provide:
Question:
A)
B)
C)
D)
Correct Answer:
Explanation:

IMPORTANT RULES:

1. Generate exactly 10 questions in total.
2. Generate exactly 5 short-answer questions.
3. Generate exactly 5 MCQs.
4. Each MCQ must have exactly 4 options.
5. Each MCQ must have only ONE correct answer.
6. Do not repeat questions.
7. Ensure answers match the document.
8. Ensure explanations support the correct answers.
9. Use only information from the document.
10. Do not invent facts.
11. Use simple English.
12. Do not generate an additional answer list.

Document:
{document_text}

Generate the questions now.
"""

    # Generate questions using Llama 3.2
    response = ollama.chat(
        model="llama3.2:3b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        options={
            "num_predict": 1500,
            "temperature": 0.1
        }
    )

    # Return generated questions
    return response["message"]["content"]
