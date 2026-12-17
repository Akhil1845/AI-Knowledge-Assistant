
import chromadb
import ollama
from pdf_reader import read_pdfs

# Connect to ChromaDB
client = chromadb.PersistentClient(path="chroma_db")

# Delete the old collection if it exists
try:
    client.delete_collection(name="my_knowledge")
    print("Old collection deleted.")

except Exception:
    print("No existing collection found.")

# Create a fresh collection
collection = client.create_collection(
    name="my_knowledge"
)

# Read PDF chunks using improved chunking
all_chunks = read_pdfs()

print("Total chunks:", len(all_chunks))

# Generate embeddings and store chunks
for i, chunk in enumerate(all_chunks):

    response = ollama.embed(
        model="nomic-embed-text",
        input=chunk["text"]
    )

    embedding = response["embeddings"][0]

    collection.add(
        ids=[str(i)],
        embeddings=[embedding],
        documents=[chunk["text"]],
        metadatas=[{
            "file_name": chunk["file_name"],
            "page_number": chunk["page_number"]
        }]
    )

    if (i + 1) % 25 == 0:
        print("Processed:", i + 1, "chunks")

print("\nData stored successfully!")

print("Total records in ChromaDB:", collection.count())
