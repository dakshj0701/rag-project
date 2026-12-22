import chromadb
from chromadb.config import Settings

settings = Settings(
    chroma_api_impl="chromadb.api.segment.SegmentAPI",
    is_persistent=True,
    persist_directory=r"C:\Users\KIIT\Projects\RAG-proj\chroma-segment-test"
)

client = chromadb.Client(settings)

collection = client.create_collection(
    name="test",
    embedding_function=None
)

collection.add(
    ids=["1"],
    documents=["Python is used in AI"],
    embeddings=[[0.1, 0.2, 0.3]]
)

print(collection.get())