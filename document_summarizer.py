
import chromadb
import ollama


# Connect to ChromaDB
client = chromadb.PersistentClient(
    path="chroma_db"
)

collection = client.get_collection(
    name="my_knowledge"
)


def summarize_document(document_id):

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

    # Combine document chunks in their stored order
    document_text = ""

    for chunk in results["documents"]:

        document_text += chunk + "\n\n"

    # Prepare summarization prompt
    prompt = f"""
You are a document summarization assistant.

Summarize the following document.

Include:
1. Main topic
2. Important concepts
3. Key points
4. Important conclusions

Use simple English.

Do not add information that is not present
in the document.

Document:
{document_text}

Summary:
"""

    # Generate summary using Llama
    response = ollama.chat(
        model="llama3.2:3b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        options={
            "num_predict": 500,
            "temperature": 0.2
        }
    )

    return response["message"]["content"]
