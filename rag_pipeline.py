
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

# Similarity threshold
distance_threshold = 0.8

# Combine relevant text
context = ""

relevant_sources = []

for i in range(len(results["documents"][0])):

    distance = results["distances"][0][i]

    if distance <= distance_threshold:

        context += results["documents"][0][i] + "\n\n"

        metadata = results["metadatas"][0][i]

        source = (
            metadata["file_name"]
            + " - Page "
            + str(metadata["page_number"])
        )

        relevant_sources.append((source, distance))


# Check whether relevant information was found
if context == "":

    print("\nNo sufficiently relevant information found.")

else:

    # Prepare prompt
    prompt = f"""
Answer the question using only the context below.

If the answer is not available in the context,
say that the documents do not contain the answer.

Use simple English.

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

    for source, distance in relevant_sources:

        print(source, "| Distance:", round(distance, 4))
