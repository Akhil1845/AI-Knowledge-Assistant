
import streamlit as st
import chromadb
import ollama

# Page configuration
st.set_page_config(
    page_title="AI Knowledge Assistant",
    page_icon="📚"
)

# Application title
st.title("📚 Personal AI Knowledge Assistant")

st.write(
    "Ask questions about your PDF documents and personal notes."
)
# PDF upload section
st.subheader("Upload PDF Documents")

uploaded_files = st.file_uploader(
    "Choose PDF files",
    type=["pdf"],
    accept_multiple_files=True
)
# Connect to ChromaDB
client = chromadb.PersistentClient(path="chroma_db")

collection = client.get_collection(
    name="my_knowledge"
)

# Question input
question = st.text_input("Enter your question:")

# Ask button
if st.button("Ask"):

    if question:

        with st.spinner("Searching documents and generating answer..."):

            # Generate question embedding
            response = ollama.embed(
                model="nomic-embed-text",
                input=question
            )

            question_embedding = response["embeddings"][0]

            # Retrieve top 3 relevant chunks
            results = collection.query(
                query_embeddings=[question_embedding],
                n_results=3
            )

            # Combine retrieved text
            context = ""

            for i in range(len(results["documents"][0])):

                context += results["documents"][0][i] + "\n\n"

            # Prepare prompt
            prompt = f"""
You are a document-based AI assistant.

Answer using ONLY the provided context.

Rules:
1. Do not use outside knowledge.
2. Do not invent information.
3. If the answer is unavailable, say so.
4. Give a simple and concise answer.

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
                    "num_predict": 150,
                    "temperature": 0.2
                }
            )

        # Display answer
        st.subheader("Answer")

        st.write(answer["message"]["content"])

        # Display unique sources
        st.subheader("Sources")

        sources = set()

        for metadata in results["metadatas"][0]:

            source = (
                metadata["file_name"],
                metadata["page_number"]
            )

            sources.add(source)

        for file_name, page_number in sorted(sources):

            st.write(file_name, "- Page", page_number)

    else:

        st.warning("Please enter a question.")
