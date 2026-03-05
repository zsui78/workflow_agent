import os
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader


load_dotenv()

_retriever = None  # cache

def _get_retriever():
    global _retriever
    if _retriever is not None:
        return _retriever

    #embeddings = OpenAIEmbeddings(model="text-embedding-ada-002")

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    # Make these configurable instead of hard-coded
    pdf_path = os.environ.get("RAG_PDF_PATH", "")
    persist_directory = os.environ.get("RAG_PERSIST_DIR", "")
    collection_name = os.environ.get("RAG_COLLECTION", "item")

    if not pdf_path or not os.path.exists(pdf_path):
        # Don’t crash import; fail gracefully at call time
        raise FileNotFoundError(f"pdf file not found: {pdf_path}")

    pages = PyPDFLoader(pdf_path).load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=10)
    pages_split = splitter.split_documents(pages)

    if persist_directory and not os.path.exists(persist_directory):
        os.makedirs(persist_directory, exist_ok=True)

    vectorstore = Chroma.from_documents(
        documents=pages_split,
        embedding=embeddings,
        persist_directory=persist_directory or None,
        collection_name=collection_name,
    )

    _retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 5})
    return _retriever

@tool
def retriever_tool(query: str) -> str:
    """Search and return item info (item code, descriptions, category, attributes) for brand owners."""
    try:
        retriever = _get_retriever()
    except Exception as e:
        return f"Retriever not initialized: {e}"

    docs = retriever.invoke(query)
    if not docs:
        return "I found no relevant information in the system"

    return "\n".join([f"document {i+1}:\n{d.page_content}" for i, d in enumerate(docs)])

