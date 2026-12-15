
import chromadb
import ollama

# Connect to existing ChromaDB
client = chromadb.PersistentClient(path="chroma_db")

collection = client.get_collection(
    name="my_knowledge"
)

# Ask the user for a question
question = input("Ask your question: ")

# Convert question into embedding
response = ollama.embed(
    model="nomic-embed-text",
    input=question
)

question_embedding = response["embeddings"][0]

# Search for relevant chunks
results = collection.query(
    query_embeddings=[question_embedding],
    n_results=3
)

# Display results
print("\nRelevant information:\n")

for i in range(len(results["documents"][0])):

    print("Result:", i + 1)

    print("Text:", results["documents"][0][i])

    print("Source:", results["metadatas"][0][i]["file_name"])

    print("Page:", results["metadatas"][0][i]["page_number"])

    print("--------------------------------")
