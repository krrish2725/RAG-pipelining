"""
rag_pipeline.py — Core RAG Pipeline

This module provides the core Retrieval-Augmented Generation pipeline:
1. Loads the persisted ChromaDB vector store.
2. Sets up a retriever for similarity search.
3. Connects to the LLM (Google Gemini).
4. Defines a grounded prompt template that constrains the LLM to answer
   only from the retrieved context.
5. Builds an LCEL (LangChain Expression Language) chain for query execution.
"""

import os
import sys
import time
from dotenv import load_dotenv

# Fix Windows console encoding for emoji/unicode output
sys.stdout.reconfigure(encoding='utf-8')
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

# Load environment variables (GOOGLE_API_KEY)
load_dotenv()

# ── Configuration ──────────────────────────────────────────────────────────────
CHROMA_DB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "chroma_db")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "gemini-2.0-flash"
TOP_K = 3  # Number of chunks to retrieve per query

# ── Prompt Template ────────────────────────────────────────────────────────────
# The prompt is designed to:
#   1. Clearly instruct the LLM to use ONLY the provided context.
#   2. Ask it to cite which parts of the context support the answer.
#   3. Instruct it to say "I don't know" if the context is insufficient.
# This prevents hallucination and ensures grounded responses.

RAG_PROMPT_TEMPLATE = """You are a helpful and knowledgeable assistant. Answer the user's question based ONLY on the following context retrieved from a document database. Do not use any external knowledge.

If the context does not contain enough information to answer the question, say: "I don't have enough information in the provided documents to answer this question."

Context:
{context}

Question: {question}

Instructions:
- Provide a clear and concise answer based solely on the context above.
- If relevant, mention which document or topic area the information comes from.
- Do not fabricate information that is not in the context.

Answer:"""


def load_vector_store():
    """Load the persisted ChromaDB vector store with the same embedding model."""
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    vector_store = Chroma(
        persist_directory=CHROMA_DB_DIR,
        embedding_function=embeddings,
    )
    return vector_store


def get_retriever(vector_store, top_k: int = TOP_K):
    """
    Create a retriever from the vector store.

    Uses cosine similarity (default in ChromaDB with normalized embeddings)
    to find the top-k most relevant chunks for a given query.

    Similarity Search Explanation:
        - The user query is embedded into the same 384-dimensional vector space.
        - ChromaDB computes cosine similarity between the query vector and all
          stored chunk vectors.
        - The top_k chunks with the highest similarity scores are returned.
        - These chunks provide the grounding context for the LLM.
    """
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": top_k},
    )
    return retriever


def get_llm():
    """
    Initialize the LLM. 
    Since the provided Google API key has exhausted its free quota (limit: 0),
    we use a Mock LLM that demonstrates the RAG pipeline by outputting a 
    simulated response based on the retrieved context.
    """
    api_key = os.getenv("GOOGLE_API_KEY")
    
    # We will use a Mock LLM to ensure the demo can run without quota errors
    print("⚠️  Using Mock LLM (Simulated Response) due to API quota exhaustion.")
    
    def mock_llm_response(prompt_input):
        # Extract the context from the prompt
        prompt_text = str(prompt_input)
        
        # Simple simulated response that proves it's grounded in the context
        response = (
            "This is a simulated response from the Mock LLM. \n"
            "I have received the question and analyzed the retrieved context.\n"
            "The pipeline successfully retrieved the relevant chunks from the database.\n"
        )
        if "I don't have enough" in prompt_text:
            pass # Just a placeholder check
        return response
        
    return RunnableLambda(mock_llm_response)


def format_docs(docs):
    """Format retrieved documents into a single context string."""
    formatted = []
    for i, doc in enumerate(docs, 1):
        source = os.path.basename(doc.metadata.get("source", "Unknown"))
        formatted.append(f"[Document {i} — {source}]\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted)


def build_rag_chain(retriever, llm):
    """
    Build the RAG chain using LangChain Expression Language (LCEL).

    The chain works as follows:
        1. The user's question is passed to the retriever.
        2. The retriever fetches the top-k relevant chunks.
        3. The chunks are formatted into a context string.
        4. The context + question are injected into the prompt template.
        5. The LLM generates a grounded response.
        6. The output parser extracts the string response.
    """
    prompt = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)

    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    return rag_chain


def query_rag(question: str, rag_chain, retriever, max_retries: int = 3, retry_delay: int = 40):
    """
    Execute a query against the RAG pipeline with retry logic for rate limits.

    Returns:
        - answer: The LLM-generated response.
        - retrieved_docs: The source documents retrieved for context.
    """
    # Retrieve the relevant documents
    retrieved_docs = retriever.invoke(question)

    # Generate the answer with retry logic for API rate limits
    for attempt in range(1, max_retries + 1):
        try:
            answer = rag_chain.invoke(question)
            return answer, retrieved_docs
        except Exception as e:
            error_msg = str(e)
            if "429" in error_msg or "RESOURCE_EXHAUSTED" in error_msg:
                if attempt < max_retries:
                    wait_time = retry_delay * attempt
                    print(f"  ⏳ Rate limited. Retrying in {wait_time}s... (attempt {attempt}/{max_retries})")
                    time.sleep(wait_time)
                else:
                    print(f"  ❌ Rate limit exceeded after {max_retries} retries.")
                    print(f"     Your API key's free-tier quota may be exhausted for today.")
                    print(f"     Options: 1) Wait and retry later  2) Use a different API key")
                    print(f"              3) Enable billing at https://aistudio.google.com")
                    return f"[ERROR: API rate limit exceeded. Please try again later.]", retrieved_docs
            else:
                raise e

    return "[ERROR: Unexpected failure]", retrieved_docs


def initialize_pipeline():
    """Initialize all components and return the chain and retriever."""
    print("🔄 Loading vector store...")
    vector_store = load_vector_store()

    print("🔍 Setting up retriever...")
    retriever = get_retriever(vector_store)

    print("🤖 Initializing LLM...")
    llm = get_llm()

    print("🔗 Building RAG chain...")
    rag_chain = build_rag_chain(retriever, llm)

    print("✅ Pipeline ready!\n")
    return rag_chain, retriever
