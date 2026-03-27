from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv
import os

load_dotenv()

def load_documents(docs_path="docs"):
    """Load all text documents from the docs directory."""
    print(f"Loading documents from {docs_path}...")

    # Check if docs directory exists.
    if not os.path.exists(docs_path):
        raise FileNotFoundError(f"The directory {docs_path} doesn't exist")
    
    # Load all .txt files from docs directory.
    loader = DirectoryLoader(path=docs_path, glob="*.txt", loader_cls=TextLoader)
    documents = loader.load()

    if len(documents) == 0:
        raise FileNotFoundError(f"No .txt files found in {docs_path}")
    

    for i, doc in enumerate(documents[:2]):
        print(f"\nDocument {i+1}:")
        print(f"  source: {doc.metadata.get('source', 'unknown')}")
        print(f"  content length: {len(doc.page_content)} characters")
        print(f"  content preview: {doc.page_content[:100]!r}")
        print(f"  metadata: {doc.metadata}")

    return documents


def split_documents(documents, chunk_size=800, chunk_overlap=0):
    """Split loaded documents into smaller chunks for embedding."""
    splitter = CharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks from {len(documents)} documents")
    return chunks


def create_vector_store(chunks, persist_directory="db/chroma_db"):
    """Embed chunks and store them in a local Chroma vector database."""
    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError("OPENAI_API_KEY not found. Add it to your .env file.")

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory,
        collection_name="rag_docs",
        collection_metadata={"hnsw:space": "cosine"}
    )
    print(f"Vector store created and persisted to {persist_directory}")
    return vector_store

def main():
    # 1) Load source docs.
    documents = load_documents(docs_path="docs")

    # 2) Split docs into chunks.
    chunks = split_documents(documents)

    # 3) Create/persist vector store.
    create_vector_store(chunks, persist_directory="chroma_db")

    print("Ingestion completed successfully")


if __name__ == "__main__":
    main()
