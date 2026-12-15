
import ollama

client = ollama.Client(timeout=180.0)

response = client.chat(
    model="llama3.2:3b",
    messages=[
        {
            "role": "user",
            "content": "Say hello in one sentence."
        }
    ]
)

print(response.message.content)
