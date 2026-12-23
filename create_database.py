from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore

load_dotenv()

# 1. Load PDF
data = PyPDFLoader("document loaders/deeplearning.pdf")
docs = data.load()

# 2. Split into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
chunks = splitter.split_documents(docs)

# 3. Create local embeddings
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 4. Store into Qdrant on local disk
vectorstore = QdrantVectorStore.from_documents(
    documents=chunks,
    embedding=embedding,
    path="qdrant_db",
    collection_name="deeplearning"
)

