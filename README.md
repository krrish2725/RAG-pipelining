# 🔍 RAG Pipeline — Retrieval-Augmented Generation System

A complete **Retrieval-Augmented Generation (RAG)** pipeline built in Python that answers user queries by retrieving relevant information from a custom document dataset and generating accurate, context-aware responses using a Large Language Model (LLM).

---

## 📋 Table of Contents

- [Architecture Overview](#architecture-overview)
- [Environment Setup \& Dependencies](#environment-setup--dependencies)
- [Dataset Selection \& Preprocessing](#dataset-selection--preprocessing)
- [Embedding Model](#embedding-model)
- [Vector Database \& Similarity Search](#vector-database--similarity-search)
- [Chunking Strategy](#chunking-strategy)
- [Prompt Design Strategy](#prompt-design-strategy)
- [How to Run](#how-to-run)
- [Sample Test Cases](#sample-test-cases)
- [Challenges \& Proposed Improvements](#challenges--proposed-improvements)

---

## 🏗️ Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                     RAG PIPELINE ARCHITECTURE                   │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌──────────┐    ┌──────────┐    ┌───────────┐    ┌──────────┐ │
│  │  Text     │───▶│  Chunk   │───▶│ Embedding │───▶│ ChromaDB │ │
│  │  Files    │    │  Splitter│    │ Model     │    │ (Vector  │ │
│  │  (data/) │    │          │    │(MiniLM)   │    │  Store)  │ │
│  └──────────┘    └──────────┘    └───────────┘    └────┬─────┘ │
│                                                        │       │
│                  INGESTION PHASE (ingest.py)            │       │
│  ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─│─ ─ ─ │
│                  QUERY PHASE (rag_pipeline.py)          │       │
│                                                        │       │
│  ┌──────────┐    ┌──────────┐    ┌───────────┐         │       │
│  │  User    │───▶│ Embedding│───▶│ Similarity│◀────────┘       │
│  │  Query   │    │ Model    │    │  Search   │                 │
│  └──────────┘    └──────────┘    └─────┬─────┘                 │
│                                        │                       │
│                                        ▼                       │
│                                  ┌───────────┐                 │
│                                  │  Prompt    │                 │
│                                  │ Template + │                 │
│                                  │  Context   │                 │
│                                  └─────┬─────┘                 │
│                                        │                       │
│                                        ▼                       │
│                                  ┌───────────┐                 │
│                                  │  Gemini   │                 │
│                                  │  LLM      │                 │
│                                  └─────┬─────┘                 │
│                                        │                       │
│                                        ▼                       │
│                                  ┌───────────┐                 │
│                                  │ Grounded  │                 │
│                                  │ Response  │                 │
│                                  └───────────┘                 │
└─────────────────────────────────────────────────────────────────┘
```

The pipeline operates in two phases:

### Phase 1: Ingestion (`src/ingest.py`)
1. **Document Loading** — Reads all `.txt` files from the `data/` directory.
2. **Chunking** — Splits documents into smaller overlapping chunks (~500 chars).
3. **Embedding** — Converts each chunk into a 384-dimensional vector.
4. **Storage** — Persists the vectors in ChromaDB on disk.

### Phase 2: Query (`src/rag_pipeline.py` + `src/app.py`)
1. **Query Embedding** — The user's question is embedded using the same model.
2. **Similarity Search** — ChromaDB finds the top-3 most similar chunks.
3. **Context Assembly** — Retrieved chunks are formatted into a prompt.
4. **LLM Generation** — Gemini generates a response grounded in the context.

---

## ⚙️ Environment Setup & Dependencies

### Prerequisites
- **Python 3.10+**
- **Google API Key** (free from [Google AI Studio](https://aistudio.google.com/app/apikey))

### Installation

```bash
# 1. Clone the repository
git clone <repo-url>
cd RAG-pipelining

# 2. Create a virtual environment
python -m venv venv

# 3. Activate the virtual environment
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# 4. Install dependencies
pip install -r requirements.txt

# 5. Set up your API key
cp .env.example .env
# Edit .env and add your GOOGLE_API_KEY
```

### Dependencies

| Package | Purpose |
|---------|---------|
| `langchain` | Orchestration framework for the RAG pipeline |
| `langchain-community` | Community integrations (ChromaDB, TextLoader) |
| `langchain-huggingface` | HuggingFace embedding model integration |
| `langchain-google-genai` | Google Gemini LLM integration |
| `chromadb` | Vector database for storing/querying embeddings |
| `sentence-transformers` | Pre-trained embedding models |
| `python-dotenv` | Environment variable management |

---

## 📚 Dataset Selection & Preprocessing

### Dataset Topic: Artificial Intelligence

The dataset consists of **5 curated text documents** covering different aspects of AI:

| File | Topic | Content |
|------|-------|---------|
| `ai_history.txt` | History of AI | Origins, AI winters, milestones (Deep Blue, AlphaGo) |
| `machine_learning.txt` | ML Fundamentals | Supervised/unsupervised/RL, key concepts, frameworks |
| `nlp.txt` | Natural Language Processing | NLP tasks, transformers, BERT, GPT models |
| `computer_vision.txt` | Computer Vision | CNNs, object detection (YOLO), segmentation, ViT |
| `ethics_ai.txt` | AI Ethics | Bias, fairness, privacy, regulation (EU AI Act) |

### Why This Dataset?
- **Diversity**: Each document covers a distinct sub-domain of AI, enabling targeted retrieval testing.
- **Rich Content**: Documents contain specific facts, dates, names, and technical details that can be verified in responses.
- **Interconnections**: Some topics overlap (e.g., transformers appear in both NLP and Computer Vision), testing the retriever's ability to find the most relevant context.

### Preprocessing
Documents are loaded as plain text using LangChain's `TextLoader` with UTF-8 encoding. No additional preprocessing (stemming, stop-word removal) is applied because the embedding model handles raw text well and preserving original wording improves retrieval quality.

---

## 🧠 Embedding Model

**Model:** `sentence-transformers/all-MiniLM-L6-v2`

### Specifications
- **Dimensions:** 384
- **Max Sequence Length:** 256 tokens
- **Model Size:** ~80 MB
- **Training Data:** 1B+ sentence pairs

### Why This Model?
1. **Lightweight & Fast** — Runs efficiently on CPU; no GPU required.
2. **High Quality** — Consistently ranks well on sentence similarity benchmarks (STS).
3. **Open Source** — Freely available via HuggingFace, no API key needed for embeddings.
4. **Community Standard** — Widely used in RAG systems and well-documented.
5. **Normalized Embeddings** — We enable L2 normalization so cosine similarity and dot product are equivalent, which simplifies distance computation.

---

## 🗃️ Vector Database & Similarity Search

### Database: ChromaDB

ChromaDB is an open-source, lightweight vector database designed specifically for AI applications.

### Why ChromaDB?
1. **Zero Configuration** — Works out of the box with no external server needed.
2. **Persistence** — Supports local disk persistence (`chroma_db/` directory).
3. **Native LangChain Integration** — First-class support in LangChain.
4. **Efficient** — Uses HNSW (Hierarchical Navigable Small World) algorithm for fast approximate nearest neighbor search.

### Similarity Search Explanation

When a user submits a query:

1. **Query Embedding**: The query text is converted to a 384-dimensional vector using the same `all-MiniLM-L6-v2` model.
2. **Cosine Similarity**: ChromaDB computes the cosine similarity between the query vector and all stored chunk vectors:
   ```
   cosine_similarity(A, B) = (A · B) / (||A|| × ||B||)
   ```
   Since we normalize embeddings, this simplifies to a dot product.
3. **Top-K Retrieval**: The `k=3` chunks with the highest similarity scores are returned.
4. **Context Assembly**: These chunks are formatted with source metadata and passed to the LLM.

---

## ✂️ Chunking Strategy

**Method:** `RecursiveCharacterTextSplitter`
**Chunk Size:** 500 characters
**Chunk Overlap:** 50 characters

### How It Works

The `RecursiveCharacterTextSplitter` tries to split text using a hierarchy of separators:
1. `"\n\n"` — Paragraph breaks (highest priority)
2. `"\n"` — Line breaks
3. `" "` — Word boundaries
4. `""` — Character-level (last resort)

This approach preserves semantic coherence by keeping paragraphs and sentences intact whenever possible.

### Why These Parameters?
- **500 characters**: Large enough to contain meaningful context (typically 1-2 paragraphs) but small enough to be specific and reduce noise in retrieval.
- **50 characters overlap**: Ensures that context spanning a chunk boundary is not lost. About 10% overlap provides a safety margin without excessive redundancy.

---

## 💬 Prompt Design Strategy

The prompt template is carefully designed to ensure **grounded, factual responses**:

```
You are a helpful and knowledgeable assistant. Answer the user's question
based ONLY on the following context retrieved from a document database.
Do not use any external knowledge.

If the context does not contain enough information to answer the question,
say: "I don't have enough information in the provided documents to answer
this question."

Context:
{context}

Question: {question}

Instructions:
- Provide a clear and concise answer based solely on the context above.
- If relevant, mention which document or topic area the information comes from.
- Do not fabricate information that is not in the context.
```

### Design Principles
1. **Strict Grounding**: The LLM is explicitly told to use ONLY the provided context, preventing hallucination.
2. **Graceful Failure**: If the context is insufficient, the LLM is told to admit it rather than guess.
3. **Source Attribution**: The LLM is encouraged to reference which document the information comes from.
4. **Low Temperature (0.3)**: Reduces randomness in generation, producing more deterministic and factual responses.

---

## 🚀 How to Run

### Step 1: Ingest Documents

```bash
python src/ingest.py
```

This will:
- Load all 5 documents from `data/`
- Split them into ~60-80 chunks
- Generate embeddings and store in `chroma_db/`

### Step 2: Run Test Queries

```bash
python src/app.py
```

This will run 5 pre-defined test queries and display the retrieved chunks and generated responses.

---

## 🧪 Sample Test Cases

### Query 1: "When was the term Artificial Intelligence first coined and by whom?"
- **Expected Source:** `ai_history.txt`
- **Expected Answer:** The term was coined by John McCarthy at the Dartmouth Conference in 1956.

### Query 2: "What are the three main types of machine learning?"
- **Expected Source:** `machine_learning.txt`
- **Expected Answer:** Supervised Learning, Unsupervised Learning, and Reinforcement Learning.

### Query 3: "What is the Transformer architecture and why is it important for NLP?"
- **Expected Source:** `nlp.txt`
- **Expected Answer:** Introduced in "Attention Is All You Need" (2017), it processes all tokens simultaneously using self-attention, enabling faster training and better capture of long-range dependencies.

### Query 4: "What is YOLO in the context of computer vision and how does it work?"
- **Expected Source:** `computer_vision.txt`
- **Expected Answer:** YOLO (You Only Look Once) is a real-time object detection system that processes the entire image in a single pass.

### Query 5: "What are the main ethical concerns surrounding AI, and how is the EU addressing them?"
- **Expected Source:** `ethics_ai.txt`
- **Expected Answer:** Concerns include bias, transparency, privacy, and job displacement. The EU AI Act (2024) classifies AI by risk level and imposes requirements.

> **Note:** Actual outputs depend on the LLM and will be generated when you run `python src/app.py`.

---

## ⚠️ Challenges & Proposed Improvements

### Challenges Faced
1. **Chunk Size Trade-off**: Smaller chunks increase retrieval precision but may miss broader context. Larger chunks include more context but may retrieve less relevant content.
2. **Embedding Model Limitations**: `all-MiniLM-L6-v2` has a 256-token limit; longer chunks get truncated, which may lose important information at the end of a chunk.
3. **Single-Document Dataset**: With only 5 documents, the system has limited knowledge scope. Queries outside the dataset will correctly return "I don't know" responses.
4. **No Re-ranking**: Retrieved chunks are returned by raw similarity score without a secondary re-ranking step.

### Proposed Improvements
1. **Hybrid Search**: Combine dense vector search with sparse keyword search (BM25) for better retrieval accuracy, using an ensemble retriever.
2. **Re-ranking**: Add a cross-encoder re-ranker (e.g., `cross-encoder/ms-marco-MiniLM-L-6-v2`) to improve the quality of retrieved chunks after initial retrieval.
3. **Larger Embedding Model**: Use `all-mpnet-base-v2` (768-dim) for higher quality embeddings at the cost of more compute.
4. **Document Metadata Filtering**: Add metadata (topic, date) to chunks and support filtered retrieval.
5. **Conversational Memory**: Add chat history to support multi-turn follow-up questions.
6. **Evaluation Framework**: Implement automated evaluation using metrics like RAGAS (Retrieval-Augmented Generation Assessment) to measure faithfulness, answer relevancy, and context precision.
7. **Web UI**: Build a Streamlit or Gradio interface for interactive querying.

---

## 📁 Project Structure

```
RAG pipelining/
├── data/                       # Custom document dataset
│   ├── ai_history.txt          # History of Artificial Intelligence
│   ├── machine_learning.txt    # Machine Learning Fundamentals
│   ├── nlp.txt                 # Natural Language Processing
│   ├── computer_vision.txt     # Computer Vision & Deep Learning
│   └── ethics_ai.txt           # Ethics and Responsible AI
├── src/                        # Source code
│   ├── ingest.py               # Document ingestion pipeline
│   ├── rag_pipeline.py         # Core RAG pipeline logic
│   └── app.py                  # Test queries and demo
├── chroma_db/                  # Persisted vector database (auto-generated)
├── .env                        # API keys (not committed)
├── .env.example                # Example environment file
├── .gitignore                  # Git ignore rules
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

---

## 📄 License

This project is for educational purposes as part of a RAG pipeline assignment.
