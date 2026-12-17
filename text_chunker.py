
def split_text(text, chunk_size=1000, overlap=200):

    paragraphs = text.split("\n")

    chunks = []
    current_chunk = ""

    for paragraph in paragraphs:

        paragraph = paragraph.strip()

        if paragraph == "":
            continue

        if len(paragraph) > chunk_size:

            if current_chunk != "":
                chunks.append(current_chunk.strip())
                current_chunk = ""

            start = 0

            while start < len(paragraph):

                end = start + chunk_size
                chunk = paragraph[start:end]

                chunks.append(chunk)

                start = end - overlap

        else:

            if len(current_chunk) + len(paragraph) + 1 <= chunk_size:

                current_chunk += paragraph + "\n"

            else:

                if current_chunk != "":
                    chunks.append(current_chunk.strip())

                current_chunk = paragraph + "\n"

    if current_chunk != "":
        chunks.append(current_chunk.strip())

    return chunks
