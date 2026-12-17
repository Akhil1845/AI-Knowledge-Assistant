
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

# Retrieve top 20 relevant chunks
results = collection.query(
    query_embeddings=[question_embedding],
    n_results=20
)

print("\nRetrieved Results:\n")

# Similarity threshold
distance_threshold = 0.8

# Combine relevant text
context = ""

relevant_sources = []

# Display retrieved chunks
for i in range(len(results["documents"][0])):

    distance = results["distances"][0][i]

    metadata = results["metadatas"][0][i]

    document_text = results["documents"][0][i]

    print("\nResult:", i + 1)
    print("Distance:", round(distance, 4))
    print("File:", metadata["file_name"])
    print("Page:", metadata["page_number"])
    print("Text:")
    print(document_text)

    # Select chunks within threshold
    if distance <= distance_threshold:

        context += document_text + "\n\n"

        source = (
            metadata["file_name"]
            + " - Page "
            + str(metadata["page_number"])
        )

        relevant_sources.append((source, distance))

print("\n" + "=" * 50)
print("\nCombined Retrieved Context:\n")
print(context)

print("\n" + "=" * 50)

# Check whether relevant information was found
if context.strip() == "":

    print("\nNo sufficiently relevant information found.")

else:

    # Prepare strict document-based prompt
    prompt = f"""
You are a strict document-based question-answering assistant.

Answer the question using ONLY facts explicitly available
in the provided context.

Rules:
1. Use simple English.
2. Give a clear and direct answer.
3. Do not use your general knowledge.
4. Do not assume or guess missing information.
5. Do not convert document topics into applications.
6. Include only points directly supported by the context.
7. If only some information is available, provide only
   that information.
8. If no relevant answer is available, say:
   "The documents do not contain sufficient information
   to answer this question."

Context:
{context}

Question:
{question}

Answer:
"""

    # Generate answer using Llama
    answer = ollama.chat(
        model="llama3.2:3b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        options={
            "temperature": 0.2,
            "num_predict": 500
        }
    )

    # Display answer
    print("\nAnswer:\n")
    print(answer["message"]["content"])

    # Display sources
    print("\nSources:\n")

    displayed_sources = []

    for source, distance in relevant_sources:

        # Avoid displaying duplicate source entries
        if source not in displayed_sources:

            print(source, "| Distance:", round(distance, 4))

            displayed_sources.append(source)
