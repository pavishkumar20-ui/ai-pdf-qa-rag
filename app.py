"""AI PDF Q&A using RAG (LangChain + FAISS).

Usage: python app.py sample.pdf "What is this document about?"
Retrieval runs locally with sentence-transformers embeddings.
If OPENAI_API_KEY is set, an LLM answers from retrieved context;
otherwise the top source chunks are returned as the answer.
"""
import os
import sys

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


def build_index(pdf_path: str) -> FAISS:
    docs = PyPDFLoader(pdf_path).load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(docs)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return FAISS.from_documents(chunks, embeddings)


def answer(pdf_path: str, question: str, k: int = 4) -> dict:
    index = build_index(pdf_path)
    sources = index.similarity_search(question, k=k)
    context = "\n\n".join(d.page_content for d in sources)
    if os.getenv("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        prompt = ("Answer using only this context. If the answer is not in the "
                  f"context, say so.\n\nContext:\n{context}\n\nQuestion: {question}")
        text = llm.invoke(prompt).content
    else:
        text = context
    return {"answer": text, "sources": [d.metadata for d in sources]}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit('Usage: python app.py <file.pdf> "<question>"')
    result = answer(sys.argv[1], sys.argv[2])
    print(result["answer"])
    print("\nSources:", result["sources"])
