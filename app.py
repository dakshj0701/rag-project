import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

DB_PATH = "qdrant_db"
COLLECTION_NAME = "deeplearning"

st.set_page_config(page_title="RAG Book Assistant")

st.title("📚 RAG Book Assistant")
st.write("Upload a PDF and ask questions from the document")

# Cache embeddings and LLM so they don't reload on every click
@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

@st.cache_resource
def load_llm():
    return ChatGroq(model="openai/gpt-oss-120b")

embeddings = load_embeddings()
llm = load_llm()

# --- 1. PDF Upload ---
uploaded_file = st.file_uploader("Upload a PDF book", type="pdf")

if uploaded_file:
    st.success("PDF uploaded successfully!")

    if st.button("Create Vector Database"):
        with st.spinner("Processing document..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_file.read())
                file_path = tmp_file.name

            try:
                loader = PyPDFLoader(file_path)
                docs = loader.load()

                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000,
                    chunk_overlap=200
                )
                chunks = splitter.split_documents(docs)

                # Recreates qdrant_db/ automatically if you deleted it
                vectorstore = QdrantVectorStore.from_documents(
                    documents=chunks,
                    embedding=embeddings,
                    path=DB_PATH,
                    collection_name=COLLECTION_NAME,
                )
                vectorstore.client.close()
            finally:
                if os.path.exists(file_path):
                    os.remove(file_path)

        st.success(f"Vector database created! Stored {len(chunks)} chunks.")

# --- 2. Ask Questions (only runs once qdrant_db exists) ---
if os.path.exists(DB_PATH):
    st.divider()
    st.subheader("Ask Questions From the Book")

    query = st.text_input("Enter your question")

    if query:
        with st.spinner("Searching document..."):
            vectorstore = QdrantVectorStore.from_existing_collection(
                embedding=embeddings,
                path=DB_PATH,
                collection_name=COLLECTION_NAME,
            )

            retriever = vectorstore.as_retriever(
                search_type="mmr",
                search_kwargs={
                    "k": 4,
                    "fetch_k": 10,
                    "lambda_mult": 0.5,
                }
            )

            prompt = ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        """You are a helpful AI assistant.

Use ONLY the provided context to answer the question.

If the answer is not present in the context,
say: "I could not find the answer in the document."
"""
                    ),
                    (
                        "human",
                        """Context:
{context}

Question:
{question}
"""
                    )
                ]
            )

            docs = retriever.invoke(query)
            vectorstore.client.close()

            context = "\n\n".join([doc.page_content for doc in docs])

            final_prompt = prompt.invoke({
                "context": context,
                "question": query
            })

            response = llm.invoke(final_prompt)

            st.write("### AI Answer")
            st.write(response.content)