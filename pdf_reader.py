
import os
import pymupdf
from text_chunker import split_text


def read_pdfs():

    folder_path = "Documents"

    all_chunks = []

    for file_name in os.listdir(folder_path):

        if file_name.lower().endswith(".pdf"):

            pdf_path = os.path.join(folder_path, file_name)

            document = pymupdf.open(pdf_path)

            for page_number, page in enumerate(document):

                text = page.get_text()

                chunks = split_text(text)

                for chunk in chunks:

                    chunk_data = {
                        "text": chunk,
                        "file_name": file_name,
                        "page_number": page_number + 1
                    }

                    all_chunks.append(chunk_data)

            document.close()

    return all_chunks


if __name__ == "__main__":

    all_chunks = read_pdfs()

    print("Total chunks:", len(all_chunks))

    for chunk in all_chunks[:3]:
        print("\n", chunk)
