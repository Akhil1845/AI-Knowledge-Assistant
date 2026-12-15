
import chromadb
import ollama
from pdf_reader import read_pdfs

# Connect to ChromaDB
client = chromadb.PersistentClient(path="chroma_db")

# Create a collection
collection = client.get_or_create_collection(
    name="my_knowledge"
)

# Read PDF chunks
all_chunks = read_pdfs()

print("Total chunks:", len(all_chunks))

# Store each chunk in ChromaDB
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

print("\nData stored successfully!")

print("Total records in ChromaDB:", collection.count())
