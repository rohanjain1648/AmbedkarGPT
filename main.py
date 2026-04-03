"""
Simple RAG CLI using LangChain, ChromaDB, HuggingFace embeddings and Ollama (Mistral 7B).

Features:
- Load `speech.txt`.
- Split into chunks using CharacterTextSplitter.
- Create embeddings (sentence-transformers/all-MiniLM-L6-v2) and store in ChromaDB.
- Build a retrieval QA chain with Ollama LLM.
- Interactive command-line Q&A.

Notes:
- Ensure Ollama is installed and `ollama pull mistral` has been run locally before using the script.
- No API keys or cloud services required.
"""
import argparse
import os
from pathlib import Path
from typing import Optional

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter

from langchain_community.embeddings.ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA


CHROMA_DIR = "chroma_db"
SPEECH_FILE = "speech.txt"


def build_embeddings_and_store(speech_path: str, persist_directory: str = CHROMA_DIR, chunk_size: int = 500, chunk_overlap: int = 50):
    """Load the speech, split into chunks, compute embeddings and persist them to Chroma.

    Returns the Chroma vectorstore object.
    """
    print(f"Loading document from {speech_path}...")
    loader = TextLoader(speech_path, encoding="utf8")
    docs = loader.load()

    print(f"Splitting into chunks (size={chunk_size}, overlap={chunk_overlap})...")
    splitter = CharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    split_docs = splitter.split_documents(docs)

    print("Creating embeddings (nomic-embed-text via Ollama)...")
    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    print(f"Creating or loading Chroma DB at '{persist_directory}' and adding documents...")
    vectordb = Chroma.from_documents(split_docs, embedding=embeddings, persist_directory=persist_directory)

    print("Persisting Chroma DB to disk...")
    vectordb.persist()

    print("Index build complete.")
    return vectordb


def load_vectordb(persist_directory: str = CHROMA_DIR, embedding_model_name: str = "nomic-embed-text"):
    """Load an existing Chroma vectorstore from disk.
    Returns the Chroma vectorstore.
    """
    embeddings = OllamaEmbeddings(model=embedding_model_name)
    vectordb = Chroma(persist_directory=persist_directory, embedding_function=embeddings)
    return vectordb


def create_qa_chain(vectordb: Chroma, ollama_model: str = "mistral"):
    """Create a RetrievalQA chain using Ollama as the LLM.

    Note: ensure Ollama daemon is running and the model is pulled locally: `ollama pull mistral`
    """
    print(f"Initializing Ollama LLM with model '{ollama_model}'...")
    llm = Ollama(model=ollama_model)

    retriever = vectordb.as_retriever(search_kwargs={"k": 4})

    qa = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=retriever)
    return qa


def interactive_loop(qa_chain):
    print("\nInteractive Q&A (type 'exit' or 'quit' to stop).\n")
    while True:
        try:
            question = input("Question: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break

        print("Generating answer (based only on the speech content)...\n")
        answer = qa_chain.run(question)
        print("Answer:\n")
        print(answer)
        print("\n---\n")


def main(rebuild: bool, speech_file: str, chroma_dir: str, ollama_model: str):
    speech_path = Path(speech_file)
    if not speech_path.exists():
        raise FileNotFoundError(f"Speech file not found at {speech_path.resolve()} -- please create it with the provided content.")

    # Build or load vector store
    if rebuild or not Path(chroma_dir).exists() or not any(Path(chroma_dir).iterdir()):
        print("Building new vector index from the speech text...")
        vectordb = build_embeddings_and_store(str(speech_path), persist_directory=chroma_dir)
    else:
        print(f"Loading existing Chroma DB from '{chroma_dir}'...")
        vectordb = load_vectordb(persist_directory=chroma_dir)

    # Create Q/A chain
    qa_chain = create_qa_chain(vectordb, ollama_model=ollama_model)

    # Enter interactive Q&A
    interactive_loop(qa_chain)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simple RAG CLI using LangChain + Chroma + HuggingFaceEmbeddings + Ollama")
    parser.add_argument("--rebuild", action="store_true", help="Force rebuild of embeddings and Chroma DB")
    parser.add_argument("--speech", type=str, default=SPEECH_FILE, help="Path to speech.txt file")
    parser.add_argument("--chroma", type=str, default=CHROMA_DIR, help="Chroma DB persist directory")
    parser.add_argument("--model", type=str, default="mistral", help="Ollama model name (default: mistral)")

    args = parser.parse_args()

    main(rebuild=args.rebuild, speech_file=args.speech, chroma_dir=args.chroma, ollama_model=args.model)
