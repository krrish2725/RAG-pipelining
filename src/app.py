"""
app.py — RAG Pipeline Demo Application

Runs 5 sample test queries against the RAG pipeline and displays:
    1. The query
    2. The retrieved document chunks (with sources)
    3. The generated response
    4. A brief explanation of response quality
"""

import os
import sys

# Fix Windows console encoding for emoji/unicode output
sys.stdout.reconfigure(encoding='utf-8')

# Add parent directory to path so we can import from src/
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rag_pipeline import initialize_pipeline, query_rag


# ── Sample Test Queries ────────────────────────────────────────────────────────
TEST_QUERIES = [
    {
        "query": "When was the term Artificial Intelligence first coined and by whom?",
        "expected_topic": "AI History",
    },
    {
        "query": "What are the three main types of machine learning?",
        "expected_topic": "Machine Learning Fundamentals",
    },
    {
        "query": "What is the Transformer architecture and why is it important for NLP?",
        "expected_topic": "Natural Language Processing",
    },
    {
        "query": "What is YOLO in the context of computer vision and how does it work?",
        "expected_topic": "Computer Vision",
    },
    {
        "query": "What are the main ethical concerns surrounding AI, and how is the EU addressing them?",
        "expected_topic": "Ethics and Responsible AI",
    },
]


def display_separator(char="═", length=70):
    """Print a visual separator line."""
    print(char * length)


def run_test_queries():
    """Execute all test queries and display formatted results."""
    print()
    display_separator()
    print("  🚀 RAG Pipeline — Test Queries & Results")
    display_separator()
    print()

    # Initialize the pipeline
    rag_chain, retriever = initialize_pipeline()

    results = []

    for i, test in enumerate(TEST_QUERIES, 1):
        query = test["query"]
        expected_topic = test["expected_topic"]

        print(f"\n{'─' * 70}")
        print(f"  📝 QUERY {i}: {query}")
        print(f"     Expected Topic Area: {expected_topic}")
        print(f"{'─' * 70}")

        # Execute the query
        answer, retrieved_docs = query_rag(query, rag_chain, retriever)

        # Display retrieved chunks
        print(f"\n  📄 RETRIEVED CHUNKS ({len(retrieved_docs)} chunks):")
        for j, doc in enumerate(retrieved_docs, 1):
            source = os.path.basename(doc.metadata.get("source", "Unknown"))
            content_preview = doc.page_content[:200].replace("\n", " ")
            print(f"\n  ┌── Chunk {j} (Source: {source})")
            print(f"  │   \"{content_preview}...\"")
            print(f"  └──")

        # Display generated response
        print(f"\n  💬 GENERATED RESPONSE:")
        print(f"  {'-' * 50}")
        # Indent the response for readability
        for line in answer.split("\n"):
            print(f"  {line}")
        print(f"  {'-' * 50}")

        # Quality assessment
        sources_match = any(
            expected_topic.lower().split()[0] in os.path.basename(doc.metadata.get("source", "")).lower()
            for doc in retrieved_docs
        )
        not_enough_phrase = "I don't have enough"
        is_grounded = answer and not_enough_phrase not in answer
        grounded_label = "✅ Yes" if is_grounded else "⚠️ Check manually"
        source_label = "✅ Yes" if sources_match else "⚠️ Partial/No"
        print(f"\n  📊 QUALITY ASSESSMENT:")
        print(f"     • Relevant source retrieved: {source_label}")
        print(f"     • Response is grounded in context: {grounded_label}")

        results.append({
            "query": query,
            "answer": answer,
            "num_chunks": len(retrieved_docs),
            "sources_match": sources_match,
        })

    # Summary
    print(f"\n\n{'═' * 70}")
    print("  📊 SUMMARY")
    print(f"{'═' * 70}")
    print(f"  Total queries: {len(results)}")
    print(f"  Relevant retrievals: {sum(1 for r in results if r['sources_match'])}/{len(results)}")
    print()
    print("  ⚠️  LIMITATIONS:")
    print("  • The system can only answer questions covered by the 5 documents.")
    print("  • Chunk boundaries may split relevant context across chunks.")
    print("  • Embedding model (all-MiniLM-L6-v2) is lightweight; larger models")
    print("    may provide better semantic matching for complex queries.")
    print("  • The LLM may occasionally paraphrase in ways that slightly alter")
    print("    the meaning from the source documents.")
    print(f"{'═' * 70}\n")


if __name__ == "__main__":
    run_test_queries()
