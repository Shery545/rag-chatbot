import os
from pathlib import Path
import streamlit as st

from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains import RetrievalQA


# ---------- Basic config ----------
DATA_DIR = Path("data")           # put your files here
PERSIST_DIR = "chroma_db"         # Chroma will be saved here
EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"


# ---------- UI header ----------
st.set_page_config(page_title="RAG Chatbot", page_icon="🤖", layout="wide")
st.title("📚 Simple RAG Chatbot (OpenAI + Chroma)")


# ---------- API key check ----------
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    st.error("OPENAI_API_KEY is not set. In PowerShell:\n\n$env:OPENAI_API_KEY=\"YOUR_REAL_KEY\"")
    st.stop()


# ---------- Helpers ----------
def load_documents(folder: Path):
    """Load PDF/TXT/MD/DOCX from folder -> list[Document]."""
    if not folder.exists():
        st.error(f"Data folder not found: {folder.resolve()}")
        st.stop()

    docs = []
    for p in folder.rglob("*"):
        if not p.is_file():
            continue
        # skip Mac resource forks or sidecar metadata
        if p.name.startswith("._") or p.name.endswith(".metadata.json"):
            continue

        try:
            suf = p.suffix.lower()
            if suf == ".pdf":
                loaded = PyPDFLoader(str(p)).load()
            elif suf in {".txt", ".md"}:
                loaded = TextLoader(str(p), encoding="utf-8").load()
            elif suf == ".docx":
                loaded = Docx2txtLoader(str(p)).load()
            else:
                # unsupported → skip (keeps install tiny)
                continue

            docs.extend(loaded)
        except Exception as e:
            st.write(f"Skipped {p.name}: {e}")

    return docs


@st.cache_resource(show_spinner=True)
def build_or_load_chain():
    """Create the vector DB if missing, then return a RetrievalQA chain."""
    # If no DB yet, build it from the data folder
    if not Path(PERSIST_DIR).exists():
        st.info("Index not found — building Chroma DB from ./data ...")
        raw_docs = load_documents(DATA_DIR)
        if not raw_docs:
            st.error("No documents loaded. Put PDF/TXT/DOCX files into the ./data folder.")
            st.stop()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800, chunk_overlap=150,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        chunks = splitter.split_documents(raw_docs)
        st.write(f"Indexed {len(chunks)} chunks.")

        embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL, api_key=OPENAI_API_KEY)
        vs = Chroma.from_documents(chunks, embedding=embeddings, persist_directory=PERSIST_DIR)
        vs.persist()

    # Load the persisted DB
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL, api_key=OPENAI_API_KEY)
    vs = Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)

    # Simple retriever + chat model
    retriever = vs.as_retriever(search_kwargs={"k": 6})
    llm = ChatOpenAI(model=CHAT_MODEL, temperature=0.2, api_key=OPENAI_API_KEY)

    chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        return_source_documents=True,
    )
    return chain


# ---------- App body ----------
qa_chain = build_or_load_chain()

query = st.text_input("💬 Ask your question about the documents:", placeholder="e.g., What ratings are listed for Type KX?")
if query:
    with st.spinner("Thinking..."):
        result = qa_chain({"query": query})

    st.markdown("### 🤖 Answer")
    st.write(result["result"])

    st.markdown("### 📎 Sources")
    for i, d in enumerate(result.get("source_documents", []), 1):
        st.markdown(f"**{i}.** {d.metadata.get('source','(unknown)')}")
