import chromadb

client = chromadb.PersistentClient(path="chroma_db")

collection = client.get_collection(
    name="my_knowledge"
)

data = collection.get(
    include=["metadatas"]
)

document_types = {}

for metadata in data["metadatas"]:

    file_name = metadata["file_name"]

    file_type = metadata.get("file_type", "OLD RECORD")

    if file_name not in document_types:

        document_types[file_name] = set()

    document_types[file_name].add(file_type)

for file_name, types in document_types.items():

    print(file_name, ":", types)