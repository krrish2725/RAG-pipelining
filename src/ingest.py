"""
ingest.py — Document Ingestion Pipeline

This script handles:
1. Loading text documents from the data/ directory.
2. Splitting documents into meaningful chunks using RecursiveCharacterTextSplitter.
3. Generating embeddings using the HuggingFace sentence-transformers model.
4. Storing the embeddings in a ChromaDB vector database persisted to disk.

Chunking Logic:
    We use RecursiveCharacterTextSplitter with a chunk_size of 500 characters and
    chunk_overlap of 50 characters. This splitter tries to split text by paragraphs
    first ("\n\n"), then sentences ("\n"), then words (" "), preserving semantic
    coherence within each chunk. The overlap ensures that context is not lost at
    chunk boundaries, which is critical for accurate retrieval.
"""

import os
import sys

# Fix Windows console encoding for emoji/unicode output
sys.stdout.reconfigure(encoding='utf-8')
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# ── Configuration ──────────────────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
CHROMA_DB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "chroma_db")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


def load_documents(data_dir: str):
    """Load all .txt documents from the specified directory."""
    print(f"📂 Loading documents from: {data_dir}")
    loader = DirectoryLoader(
        data_dir,
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    documents = loader.load()
    print(f"   ✅ Loaded {len(documents)} documents")
    for doc in documents:
        source = os.path.basename(doc.metadata.get("source", "unknown"))
        print(f"      • {source} ({len(doc.page_content)} characters)")
    return documents


def split_documents(documents, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP):
    """
    Split documents into smaller chunks using RecursiveCharacterTextSplitter.

    The splitter attempts to split by the following separators in order:
        1. "\\n\\n" — paragraph breaks
        2. "\\n"   — line breaks
        3. " "     — word boundaries
        4. ""      — character-level (last resort)

    This hierarchy preserves semantic coherence. The overlap ensures continuity
    between chunks so that the retriever doesn't miss relevant context that
    spans a chunk boundary.
    """
    print(f"\n✂️  Splitting documents (chunk_size={chunk_size}, overlap={chunk_overlap})")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = text_splitter.split_documents(documents)
    print(f"   ✅ Created {len(chunks)} chunks")
    return chunks


def create_vector_store(chunks, persist_directory: str = CHROMA_DB_DIR):
    """
    Generate embeddings and store them in ChromaDB.

    Embedding Model: all-MiniLM-L6-v2
        - Produces 384-dimensional dense vectors.
        - Trained on 1B+ sentence pairs for semantic similarity.
        - Lightweight (~80MB) and fast on CPU.
        - Good balance of quality and speed for RAG use cases.
    """
    print(f"\n🧠 Initializing embedding model: {EMBEDDING_MODEL}")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    print(f"💾 Creating ChromaDB vector store at: {persist_directory}")
    # Remove old database if it exists to avoid stale data
    if os.path.exists(persist_directory):
        import shutil
        shutil.rmtree(persist_directory)
        print("   🗑️  Removed existing database")

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory,
    )

    print(f"   ✅ Stored {len(chunks)} chunks in ChromaDB")
    return vector_store


def main():
    """Run the full ingestion pipeline."""
    print("=" * 60)
    print("  RAG Pipeline — Document Ingestion")
    print("=" * 60)

    # Step 1: Load documents
    documents = load_documents(DATA_DIR)
    if not documents:
        print("❌ No documents found. Please add .txt files to the data/ directory.")
        sys.exit(1)

    # Step 2: Split into chunks
    chunks = split_documents(documents)

    # Step 3: Generate embeddings and store in ChromaDB
    vector_store = create_vector_store(chunks)

    print("\n" + "=" * 60)
    print("  ✅ Ingestion Complete!")
    print(f"  Documents: {len(documents)} | Chunks: {len(chunks)}")
    print("=" * 60)

    return vector_store


if __name__ == "__main__":
    main()
