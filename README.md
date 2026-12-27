# AI PDF Q&A - RAG with LangChain and FAISS

Ask natural-language questions about a PDF and get answers grounded in the document's own content, with the retrieved source chunks shown for verification.

## How it works
1. Load the PDF and split it into overlapping chunks.
2. Embed chunks and store them in a FAISS vector index.
3. For a question, retrieve the most relevant chunks.
4. Generate an answer using only the retrieved context (RAG), and return the sources.

## Tech stack
Python, LangChain, FAISS, sentence-transformers, pypdf, FastAPI (optional API layer)

## Run
```bash
pip install -r requirements.txt
python app.py sample.pdf "What is this document about?"
```
Set your LLM API key in the environment if you enable generation; retrieval works locally.

## Features
- Chunking with overlap for context continuity
- Semantic search over PDF content
- Source chunks returned with every answer to reduce hallucination
- Clean, modular code: loading, indexing, retrieval, answering

Author: Pavish Kumar - B.Sc AI/ML 2027, Chennai
