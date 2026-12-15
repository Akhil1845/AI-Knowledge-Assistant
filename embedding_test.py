
import ollama

response = ollama.embed(
    model="nomic-embed-text",
    input="Deep learning uses neural networks to learn patterns."
)

embedding = response["embeddings"][0]

print("Embedding generated successfully!")
print("Number of values:", len(embedding))
print("First 5 values:", embedding[:5])
