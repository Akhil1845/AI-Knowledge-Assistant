
import streamlit as st
import chromadb
import ollama
import pymupdf
from text_chunker import split_text

# Page configuration
st.set_page_config(
    page_title="AI Knowledge Assistant",
    page_icon="📚",
    layout="wide"
)

# Application title
st.title("📚 Personal AI Knowledge Assistant")

st.write(
    "Ask questions about your PDF documents and personal notes."
)

# Connect to ChromaDB
client = chromadb.PersistentClient(path="chroma_db")

collection = client.get_or_create_collection(
    name="my_knowledge"
)

# PDF upload section
st.subheader("📄 Upload PDF Documents")

uploaded_files = st.file_uploader(
    "Choose PDF files",
    type=["pdf"],
    accept_multiple_files=True,
    key="pdf_upload"
)

# Personal notes upload section
st.subheader("📝 Upload Personal Notes")

uploaded_notes = st.file_uploader(
    "Choose TXT or Markdown files",
    type=["txt", "md"],
    accept_multiple_files=True,
    key="notes_upload"
)

# Process uploaded documents
if st.button("Process Documents"):

    if uploaded_files or uploaded_notes:

        with st.spinner("Processing documents..."):

            processed_count = 0

            # Process PDF files
            for uploaded_file in uploaded_files:

                document = pymupdf.open(
                    stream=uploaded_file.getvalue(),
                    filetype="pdf"
                )

                for page_number, page in enumerate(document):

                    text = page.get_text()

                    chunks = split_text(text)

                    for chunk_number, chunk in enumerate(chunks):

                        response = ollama.embed(
                            model="nomic-embed-text",
                            input=chunk
                        )

                        embedding = response["embeddings"][0]

                        chunk_id = (
                            uploaded_file.name
                            + "_"
                            + str(page_number + 1)
                            + "_"
                            + str(chunk_number)
                        )

                        collection.upsert(
                            ids=[chunk_id],
                            embeddings=[embedding],
                            documents=[chunk],
                            metadatas=[{
                                "file_name": uploaded_file.name,
                                "page_number": page_number + 1,
                                "file_type": "PDF"
                            }]
                        )

                document.close()

                processed_count += 1

            # Process TXT and Markdown files
            for uploaded_note in uploaded_notes:

                text = uploaded_note.getvalue().decode("utf-8")

                chunks = split_text(text)

                for chunk_number, chunk in enumerate(chunks):

                    response = ollama.embed(
                        model="nomic-embed-text",
                        input=chunk
                    )

                    embedding = response["embeddings"][0]

                    chunk_id = (
                        uploaded_note.name
                        + "_"
                        + str(chunk_number)
                    )

                    collection.upsert(
                        ids=[chunk_id],
                        embeddings=[embedding],
                        documents=[chunk],
                        metadatas=[{
                            "file_name": uploaded_note.name,
                            "page_number": 0,
                            "file_type": "NOTE"
                        }]
                    )

                processed_count += 1

        st.success(
            str(processed_count)
            + " document(s) processed successfully!"
        )

# Total stored chunks
st.write("Total stored chunks:", collection.count())

st.divider()

# Document Library
st.subheader("📂 Document Library")

stored_data = collection.get(
    include=["metadatas"]
)

document_counts = {}

for metadata in stored_data["metadatas"]:

    file_name = metadata["file_name"]
    file_type = metadata.get("file_type", "PDF")

    if file_name not in document_counts:

        document_counts[file_name] = {
            "Type": file_type,
            "Chunks": 0
        }

    document_counts[file_name]["Chunks"] += 1

# Display document library
if document_counts:

    library_data = []

    for file_name, details in document_counts.items():

        library_data.append({
            "Document Name": file_name,
            "Type": details["Type"],
            "Total Chunks": details["Chunks"]
        })

    st.dataframe(
        library_data,
        use_container_width=True
    )

    st.write("Total documents:", len(library_data))

else:

    st.info("No documents uploaded yet.")

st.divider()

# Question section
st.subheader("💬 Ask Questions")

question = st.text_input("Enter your question:")

if st.button("Ask"):

    if question:

        total_records = collection.count()

        if total_records == 0:

            st.warning(
                "Please upload and process documents first."
            )

        else:

            with st.spinner(
                "Searching documents and generating answer..."
            ):

                # Generate question embedding
                response = ollama.embed(
                    model="nomic-embed-text",
                    input=question
                )

                question_embedding = response["embeddings"][0]

                # Retrieve relevant chunks
                results = collection.query(
                    query_embeddings=[question_embedding],
                    n_results=min(3, total_records)
                )

                # Combine retrieved text
                context = ""

                for i in range(len(results["documents"][0])):

                    context += (
                        results["documents"][0][i] + "\n\n"
                    )

                # Prepare prompt
                prompt = f"""
You are a personal document-based AI assistant.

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

            st.write(
                answer["message"]["content"]
            )

            # Display unique sources
            st.subheader("Sources")

            sources = set()

            for metadata in results["metadatas"][0]:

                source = (
                    metadata["file_name"],
                    metadata["page_number"],
                    metadata.get("file_type", "PDF")
                )

                sources.add(source)

            for file_name, page_number, file_type in sorted(sources):

                if file_type == "PDF":

                    st.write(
                        file_name,
                        "- Page",
                        page_number
                    )

                else:

                    st.write(
                        file_name,
                        "- Personal Note"
                    )

    else:

        st.warning("Please enter a question.")
