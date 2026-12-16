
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
            "documents"
        ]
    )

    if not results["documents"]:
        return "No content found for this document."

    # Combine document text
    document_text = ""

    for chunk in results["documents"]:
        document_text += chunk + "\n\n"

    # Prepare prompt
    prompt = f"""
You are an educational question generation assistant.

Read the following document and generate 10 important questions.

Include:
1. 5 short-answer questions.
2. 5 multiple-choice questions (MCQs).
3. Correct answers for all questions.
4. Simple explanations for the answers.

Use only the information in the document.
Do not invent information.

Document:
{document_text}
"""

    # Generate questions using Llama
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
            "temperature": 0.2
        }
    )

    return response["message"]["content"]
