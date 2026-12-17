
import streamlit as st
import chromadb
import ollama
import pymupdf
import hashlib

from text_chunker import split_text
from document_summarizer import summarize_document
from question_generator import generate_questions


# -------------------------------
# Page configuration
# -------------------------------

st.set_page_config(
    page_title="AI Knowledge Assistant",
    page_icon="📚",
    layout="wide"
)


# -------------------------------
# Session state
# -------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "summary_result" not in st.session_state:
    st.session_state.summary_result = None

if "summary_document" not in st.session_state:
    st.session_state.summary_document = None

if "questions_result" not in st.session_state:
    st.session_state.questions_result = None

if "questions_document" not in st.session_state:
    st.session_state.questions_document = None


# -------------------------------
# Clear chat
# -------------------------------

def clear_chat():
    st.session_state.messages = []


# -------------------------------
# Application title
# -------------------------------

st.title("📚 Personal AI Knowledge Assistant")

st.write(
    "Ask questions, summarize documents, "
    "generate questions, and explore your personal knowledge."
)


# -------------------------------
# Connect to ChromaDB
# -------------------------------

client = chromadb.PersistentClient(
    path="chroma_db"
)

collection = client.get_or_create_collection(
    name="my_knowledge"
)


# -------------------------------
# Generate document ID
# -------------------------------

def generate_document_id(file_name, file_type, file_content):

    content_hash = hashlib.sha256(
        file_content
    ).hexdigest()

    unique_text = (
        file_type + ":" +
        file_name + ":" +
        content_hash
    )

    document_id = hashlib.sha256(
        unique_text.encode("utf-8")
    ).hexdigest()

    return document_id


# -------------------------------
# Generate old document ID
# -------------------------------

def generate_old_document_id(file_name, file_type):

    unique_text = file_type + ":" + file_name

    document_id = hashlib.sha256(
        unique_text.encode("utf-8")
    ).hexdigest()

    return document_id


# -------------------------------
# Migrate old database records
# -------------------------------

def migrate_old_records():

    total_records = collection.count()

    if total_records == 0:
        return

    data = collection.get(
        include=["metadatas"],
        limit=total_records
    )

    ids = data["ids"]
    metadatas = data["metadatas"]

    updated_metadatas = []

    for metadata in metadatas:

        file_name = metadata.get("file_name", "Unknown")

        file_type = metadata.get("file_type")

        if not file_type:

            if file_name.lower().endswith((".txt", ".md")):
                file_type = "NOTE"
            else:
                file_type = "PDF"

        document_id = metadata.get("document_id")

        if not document_id:

            document_id = generate_old_document_id(
                file_name,
                file_type
            )

        updated_metadata = {
            "file_name": file_name,
            "file_type": file_type,
            "page_number": metadata.get("page_number", 0),
            "document_id": document_id
        }

        updated_metadatas.append(updated_metadata)

    if ids:

        collection.update(
            ids=ids,
            metadatas=updated_metadatas
        )


# Run migration

migrate_old_records()


# -------------------------------
# Sidebar - Document Management
# -------------------------------

st.sidebar.title("📂 Document Management")

st.sidebar.subheader("Upload PDF Documents")

uploaded_files = st.sidebar.file_uploader(
    "Choose PDF files",
    type=["pdf"],
    accept_multiple_files=True,
    key="pdf_upload"
)

st.sidebar.subheader("Upload Personal Notes")

uploaded_notes = st.sidebar.file_uploader(
    "Choose TXT or Markdown files",
    type=["txt", "md"],
    accept_multiple_files=True,
    key="notes_upload"
)


# -------------------------------
# Process uploaded documents
# -------------------------------

if st.sidebar.button("Process Documents"):

    if uploaded_files or uploaded_notes:

        try:

            with st.spinner("Processing documents..."):

                processed_count = 0

                # -------------------------------
                # Process PDF files
                # -------------------------------

                for uploaded_file in uploaded_files:

                    file_content = uploaded_file.getvalue()

                    document = pymupdf.open(
                        stream=file_content,
                        filetype="pdf"
                    )

                    document_chunks = []

                    for page_number, page in enumerate(document):

                        text = page.get_text()

                        chunks = split_text(text)

                        for chunk in chunks:

                            document_chunks.append({
                                "text": chunk,
                                "page_number": page_number + 1
                            })

                    document.close()

                    file_name = uploaded_file.name
                    file_type = "PDF"

                    document_id = generate_document_id(
                        file_name,
                        file_type,
                        file_content
                    )

                    embeddings = []

                    for chunk in document_chunks:

                        response = ollama.embed(
                            model="nomic-embed-text",
                            input=chunk["text"]
                        )

                        embeddings.append(
                            response["embeddings"][0]
                        )

                    if document_chunks:

                        collection.delete(
                            where={
                                "document_id": document_id
                            }
                        )

                        ids = []
                        texts = []
                        metadatas = []

                        for i, chunk in enumerate(document_chunks):

                            ids.append(
                                document_id + "_" + str(i)
                            )

                            texts.append(chunk["text"])

                            metadatas.append({
                                "file_name": file_name,
                                "file_type": file_type,
                                "page_number": chunk["page_number"],
                                "document_id": document_id
                            })

                        collection.upsert(
                            ids=ids,
                            embeddings=embeddings,
                            documents=texts,
                            metadatas=metadatas
                        )

                        processed_count += 1

                    else:

                        st.sidebar.warning(
                            file_name + " contains no extractable text."
                        )

                # -------------------------------
                # Process TXT and Markdown files
                # -------------------------------

                for uploaded_note in uploaded_notes:

                    file_content = uploaded_note.getvalue()

                    text = file_content.decode(
                        "utf-8",
                        errors="replace"
                    )

                    chunks = split_text(text)

                    file_name = uploaded_note.name
                    file_type = "NOTE"

                    document_id = generate_document_id(
                        file_name,
                        file_type,
                        file_content
                    )

                    embeddings = []

                    for chunk in chunks:

                        response = ollama.embed(
                            model="nomic-embed-text",
                            input=chunk
                        )

                        embeddings.append(
                            response["embeddings"][0]
                        )

                    if chunks:

                        collection.delete(
                            where={
                                "document_id": document_id
                            }
                        )

                        ids = []
                        metadatas = []

                        for i in range(len(chunks)):

                            ids.append(
                                document_id + "_" + str(i)
                            )

                            metadatas.append({
                                "file_name": file_name,
                                "file_type": file_type,
                                "page_number": 0,
                                "document_id": document_id
                            })

                        collection.upsert(
                            ids=ids,
                            embeddings=embeddings,
                            documents=chunks,
                            metadatas=metadatas
                        )

                        processed_count += 1

                    else:

                        st.sidebar.warning(
                            file_name + " is empty."
                        )

            st.sidebar.success(
                str(processed_count)
                + " document(s) processed successfully!"
            )

            st.session_state.summary_result = None
            st.session_state.summary_document = None

            st.session_state.questions_result = None
            st.session_state.questions_document = None

            st.session_state.messages = []

            st.rerun()

        except Exception as error:

            st.sidebar.error(
                "Document processing failed: " + str(error)
            )

    else:

        st.sidebar.warning(
            "Please select documents first."
        )


# -------------------------------
# Document Library
# -------------------------------

st.sidebar.divider()

st.sidebar.subheader("📚 Document Library")

total_records = collection.count()

stored_data = collection.get(
    include=["metadatas"],
    limit=total_records
)

document_library = {}

for metadata in stored_data["metadatas"]:

    document_id = metadata.get("document_id")

    if not document_id:
        continue

    if document_id not in document_library:

        document_library[document_id] = {
            "file_name": metadata["file_name"],
            "file_type": metadata["file_type"],
            "chunks": 0
        }

    document_library[document_id]["chunks"] += 1


if document_library:

    for document_id, details in document_library.items():

        st.sidebar.write(
            "**" + details["file_name"] + "**"
        )

        st.sidebar.caption(
            details["file_type"]
            + " | "
            + str(details["chunks"])
            + " chunks"
        )

        if st.sidebar.button(
            "Delete",
            key="delete_" + document_id
        ):

            collection.delete(
                where={
                    "document_id": document_id
                }
            )

            if st.session_state.summary_document == document_id:

                st.session_state.summary_document = None
                st.session_state.summary_result = None

            if st.session_state.questions_document == document_id:

                st.session_state.questions_document = None
                st.session_state.questions_result = None

            st.session_state.messages = []

            st.sidebar.success(
                details["file_name"] + " deleted!"
            )

            st.rerun()

else:

    st.sidebar.info("No documents uploaded yet.")


st.sidebar.write(
    "Total documents:",
    len(document_library)
)

st.sidebar.write(
    "Total stored chunks:",
    collection.count()
)


# -------------------------------
# Document Summarization
# -------------------------------

st.divider()

st.header("📖 Document Summarization")

if document_library:

    selected_document = st.selectbox(
        "Select a document to summarize",
        options=list(document_library.keys()),
        format_func=lambda document_id:
            document_library[document_id]["file_name"],
        key="summary_document_select"
    )

    if st.button("Summarize Document"):

        with st.spinner("Generating document summary..."):

            try:

                summary = summarize_document(
                    selected_document
                )

                st.session_state.summary_result = summary

                st.session_state.summary_document = selected_document

            except Exception as error:

                st.error(
                    "Summarization failed: " + str(error)
                )

    if (
        st.session_state.summary_result
        and st.session_state.summary_document == selected_document
    ):

        st.subheader("Generated Summary")

        st.markdown(
            st.session_state.summary_result
        )

        st.download_button(
            label="📥 Download Summary",
            data=st.session_state.summary_result,
            file_name="document_summary.txt",
            mime="text/plain"
        )

        st.caption(
            "Document: "
            + document_library[selected_document]["file_name"]
        )

else:

    st.info(
        "Upload and process a document to generate a summary."
    )


# -------------------------------
# Question Generation
# -------------------------------

st.divider()

st.header("📝 Question Generation")

if document_library:

    selected_question_document = st.selectbox(
        "Select a document to generate questions",
        options=list(document_library.keys()),
        format_func=lambda document_id:
            document_library[document_id]["file_name"],
        key="question_document_select"
    )

    if st.button("Generate Questions"):

        with st.spinner("Generating questions using Llama..."):

            try:

                questions = generate_questions(
                    selected_question_document
                )

                st.session_state.questions_result = questions

                st.session_state.questions_document = (
                    selected_question_document
                )

            except Exception as error:

                st.error(
                    "Question generation failed: " + str(error)
                )

    if (
        st.session_state.questions_result
        and st.session_state.questions_document == selected_question_document
    ):

        st.subheader("Generated Questions")

        st.markdown(
            st.session_state.questions_result
        )

        st.download_button(
            label="📥 Download Questions",
            data=st.session_state.questions_result,
            file_name="generated_questions.txt",
            mime="text/plain"
        )

        st.caption(
            "Document: "
            + document_library[selected_question_document]["file_name"]
        )

else:

    st.info(
        "Upload and process a document to generate questions."
    )


# -------------------------------
# Chat - Document Selection
# -------------------------------

st.divider()

st.header("💬 Ask Questions")

if document_library:

    chat_options = ["All Documents"] + list(document_library.keys())

    selected_chat_document = st.selectbox(
        "📄 Chat with Document",
        options=chat_options,
        format_func=lambda document_id:
            "All Documents"
            if document_id == "All Documents"
            else document_library[document_id]["file_name"],
        key="chat_document_select",
        on_change=clear_chat
    )

else:

    selected_chat_document = None


# -------------------------------
# Chat History Controls
# -------------------------------

col1, col2 = st.columns([5, 1])

with col2:

    if st.button("Clear Chat"):

        st.session_state.messages = []

        st.rerun()


# -------------------------------
# Display Previous Messages
# -------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.write(message["content"])

        if message["role"] == "assistant":

            if message.get("sources"):

                with st.expander("📄 Sources"):

                    for source in message["sources"]:

                        st.write(
                            source["source"]
                            + " | Distance: "
                            + str(source["distance"])
                        )


# -------------------------------
# Ask Questions
# -------------------------------

question = st.chat_input(
    "Ask a question about your documents..."
)


# -------------------------------
# Process user question
# -------------------------------

if question:

    if collection.count() == 0:

        st.warning(
            "Please upload and process documents first."
        )

    else:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):

            st.write(question)

        with st.chat_message("assistant"):

            with st.spinner(
                "Searching documents and generating answer..."
            ):

                try:

                    # -------------------------------
                    # Generate question embedding
                    # -------------------------------

                    response = ollama.embed(
                        model="nomic-embed-text",
                        input=question
                    )

                    question_embedding = response["embeddings"][0]


                    # -------------------------------
                    # Prepare document filter
                    # -------------------------------

                    query_filter = None

                    if selected_chat_document != "All Documents":

                        query_filter = {
                            "document_id": selected_chat_document
                        }


                    # -------------------------------
                    # Search relevant chunks
                    # -------------------------------

                    query_arguments = {
                        "query_embeddings": [question_embedding],
                        "n_results": min(5, collection.count())
                    }

                    if query_filter:

                        query_arguments["where"] = query_filter

                    results = collection.query(
                        **query_arguments
                    )


                    # -------------------------------
                    # Retrieve documents, metadata
                    # and distances
                    # -------------------------------

                    retrieved_documents = results["documents"][0] or []

                    retrieved_metadatas = results["metadatas"][0] or []

                    retrieved_distances = results["distances"][0] or []


                    # -------------------------------
                    # Remove exact and fully
                    # overlapping chunks
                    # -------------------------------

                    unique_documents = []
                    unique_metadatas = []
                    unique_distances = []

                    normalized_documents = []

                    # Normalize retrieved text for comparison

                    for retrieved_text in retrieved_documents:

                        clean_text = " ".join(
                            retrieved_text.lower().split()
                        )

                        normalized_documents.append(clean_text)


                    # Check each chunk

                    for i, retrieved_text in enumerate(retrieved_documents):

                        clean_text = normalized_documents[i]

                        if clean_text == "":
                            continue

                        duplicate = False

                        for j, other_text in enumerate(normalized_documents):

                            if i == j:
                                continue

                            # Skip a shorter chunk if its complete
                            # text is already present in a longer chunk.

                            if len(clean_text) < len(other_text):

                                if clean_text in other_text:

                                    duplicate = True
                                    break


                        # Keep only non-duplicate chunks

                        if not duplicate:

                            unique_documents.append(
                                retrieved_text.strip()
                            )

                            unique_metadatas.append(
                                retrieved_metadatas[i]
                            )

                            unique_distances.append(
                                retrieved_distances[i]
                            )


                    # Update retrieved results

                    retrieved_documents = unique_documents

                    retrieved_metadatas = unique_metadatas

                    retrieved_distances = unique_distances


                    # -------------------------------
                    # Prepare source and debug lists
                    # -------------------------------

                    source_list = []

                    debug_chunks = []


                    # -------------------------------
                    # Check retrieved results
                    # -------------------------------

                    if not retrieved_documents:

                        answer_text = (
                            "I could not find relevant information "
                            "in the selected document."
                        )

                    else:

                        # -------------------------------
                        # Build document context
                        # -------------------------------

                        context_parts = []

                        for i, retrieved_text in enumerate(retrieved_documents):

                            metadata = retrieved_metadatas[i]

                            file_name = metadata.get(
                                "file_name",
                                "Unknown file"
                            )

                            file_type = metadata.get(
                                "file_type",
                                "PDF"
                            )

                            page_number = metadata.get(
                                "page_number",
                                0
                            )

                            if file_type == "PDF":

                                source = (
                                    file_name
                                    + " - Page "
                                    + str(page_number)
                                )

                            else:

                                source = (
                                    file_name
                                    + " - Personal Note"
                                )


                            context_parts.append(
                                "SOURCE: "
                                + source
                                + "\nCONTENT:\n"
                                + retrieved_text
                            )

                            distance = retrieved_distances[i]

                            source_list.append({
                                "source": source,
                                "distance": round(distance, 4)
                            })

                            debug_chunks.append({
                                "source": source,
                                "distance": round(distance, 4),
                                "text": retrieved_text
                            })


                        context = "\n\n".join(context_parts)


                        # -------------------------------
                        # Build conversation history
                        # -------------------------------

                        chat_history = ""

                        for message in st.session_state.messages[:-1]:

                            chat_history += (
                                message["role"]
                                + ": "
                                + message["content"]
                                + "\n"
                            )


                        # -------------------------------
                        # Prepare improved prompt
                        # -------------------------------

                        prompt = f"""
You are a personal document-based AI assistant.

Answer the latest question using ONLY the document context below.

Important rules:

1. Do not use outside knowledge.
2. Do not invent facts or examples.
3. Read the source text carefully before answering.
4. If the context contains a comparison, keep each fact
   under its correct heading or category.
5. Never move a value from one category to another.
6. Do not combine separate statements into a new claim.
7. If two passages contradict each other, explain that
   the provided passages are inconsistent.
8. If the context does not contain enough information,
   clearly say so.
9. Give simple and concise answers.
10. Use conversation history only to understand follow-up
    questions.
11. Previous assistant answers are not evidence.
12. Do not claim a source says something unless it
    appears in the document context.

Previous conversation:

{chat_history}

Document context:

{context}

Latest question:

{question}

Answer using only the document context:
"""


                        # -------------------------------
                        # Generate answer using Llama
                        # -------------------------------

                        answer = ollama.chat(
                            model="llama3.2:3b",
                            messages=[
                                {
                                    "role": "user",
                                    "content": prompt
                                }
                            ],
                            options={
                                "num_predict": 400,
                                "temperature": 0.1
                            }
                        )

                        answer_text = answer["message"]["content"]


                    # -------------------------------
                    # Display answer
                    # -------------------------------

                    st.write(answer_text)


                    # -------------------------------
                    # Display sources and distances
                    # -------------------------------

                    if source_list:

                        with st.expander(
                            "📄 Sources and Similarity Distances"
                        ):

                            for source in source_list:

                                st.write(
                                    source["source"]
                                    + " | Distance: "
                                    + str(source["distance"])
                                )

                        st.caption(
                            "Lower distance means a closer match. "
                            "Distance is not a confidence percentage."
                        )


                    # -------------------------------
                    # Display retrieved context
                    # for debugging
                    # -------------------------------

                    if debug_chunks:

                        with st.expander(
                            "🔍 Retrieved context (debug)"
                        ):

                            for i, chunk in enumerate(debug_chunks):

                                st.markdown(
                                    "**Chunk "
                                    + str(i + 1)
                                    + " — "
                                    + chunk["source"]
                                    + "**"
                                )

                                st.caption(
                                    "Distance: "
                                    + str(chunk["distance"])
                                )

                                st.write(chunk["text"])

                                st.divider()


                    # -------------------------------
                    # Save assistant answer and sources
                    # -------------------------------

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer_text,
                        "sources": source_list
                    })


                except Exception as error:

                    st.error(
                        "Something went wrong: " + str(error)
                    )
