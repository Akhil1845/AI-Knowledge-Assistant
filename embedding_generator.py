
import ollama
from pdf_reader import read_pdfs

# Read all PDF chunks
all_chunks = read_pdfs()

print("Total chunks:", len(all_chunks))

# Store generated embeddings
all_embeddings = []

# Generate embedding for each chunk
for chunk in all_chunks:

    response = ollama.embed(
        model="nomic-embed-text",
        input=chunk["text"]
    )

    embedding = response["embeddings"][0]

    all_embeddings.append(embedding)

print("\nEmbedding generation completed!")

print("Total embeddings:", len(all_embeddings))

print("Values in first embedding:", len(all_embeddings[0]))
