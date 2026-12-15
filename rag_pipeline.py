
import chromadb
import ollama

# Connect to ChromaDB
client = chromadb.PersistentClient(path="chroma_db")

collection = client.get_collection(
    name="my_knowledge"
)

# Get question from user
question = input("Ask your question: ")

# Convert question into embedding
response = ollama.embed(
    model="nomic-embed-text",
    input=question
)

question_embedding = response["embeddings"][0]

# Retrieve relevant chunks
results = collection.query(
    query_embeddings=[question_embedding],
    n_results=5
)

# Combine retrieved text
context = ""

for i in range(len(results["documents"][0])):

    context += results["documents"][0][i] + "\n\n"

# Prepare prompt for Llama
prompt = f"""
Answer the question using only the context below.

If the answer is not available in the context,
say that the documents do not contain the answer.

Context:
{context}

Question:
{question}
"""

# Generate answer using Llama
answer = ollama.chat(
    model="llama3.2:3b",
    messages=[
        {
            "role": "user",
            "content": prompt
        }
    ]
)

# Display answer
print("\nAnswer:\n")
print(answer["message"]["content"])

# Display sources
print("\nSources:\n")

for metadata in results["metadatas"][0]:

    print(
        metadata["file_name"],
        "- Page",
        metadata["page_number"]
    )
