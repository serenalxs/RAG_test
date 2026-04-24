import streamlit as st
from io import BytesIO
import fitz  # PyMuPDF

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings
from langchain_ollama import OllamaLLM
from langchain_text_splitters import RecursiveCharacterTextSplitter


# -------------------------------
# Load PDFs using PyMuPDF
# -------------------------------
def load_documents(uploaded_files):
    documents = []
    for uploaded_file in uploaded_files:
        pdf_content = BytesIO(uploaded_file.read())
        doc = fitz.open(stream=pdf_content, filetype="pdf")
        text = "".join(page.get_text() for page in doc)
        doc.close()
        if text:
            documents.append(Document(page_content=text, metadata={"file_name": uploaded_file.name}))
    return documents


# -------------------------------
# Vector Store Setup
# -------------------------------
def get_vector_store(uploaded_files):
    documents = load_documents(uploaded_files)
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    return FAISS.from_documents(chunks, embeddings)


# -------------------------------
# Format retrieved documents
# -------------------------------
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


# -------------------------------
# Build RAG Chain
# -------------------------------
def get_rag_chain(vector_store):
    llm = OllamaLLM(model="mistral:latest")
    retriever = vector_store.as_retriever()
    prompt = ChatPromptTemplate.from_template(
        "Answer the question based only on the following context:\n\n{context}\n\nQuestion: {question}"
    )
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return rag_chain


# -------------------------------
# Generate Response
# -------------------------------
def get_response(user_input):
    rag_chain = get_rag_chain(st.session_state.vector_store)
    response = rag_chain.invoke(user_input)
    return response


# -------------------------------
# Streamlit UI
# -------------------------------
st.set_page_config(page_title="Chat with PDF", layout="wide")
st.header("📚 Chat with your PDFs using mistral:latest (Ollama)")

uploaded_files = []
with st.sidebar:
    st.header("📄 Upload PDF(s)")
    uploaded_files = st.file_uploader("Upload your PDFs", type="pdf", accept_multiple_files=True)

if uploaded_files:
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = get_vector_store(uploaded_files)

    user_input = st.chat_input("Type your message...")
    if user_input and user_input.strip() != "":
        response = get_response(user_input)
        with st.chat_message("User"):
            st.write(user_input)
        with st.chat_message("AI"):
            st.write(response)
