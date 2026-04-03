# AmbedkarGPT-Intern-Task: Simple RAG CLI using LangChain + ChromaDB + HuggingFaceEmbeddings + Ollama (Mistral 7B)

This repository contains a command-line Q&A system that ingests the text from `speech.txt` (a short excerpt from Dr. B.R. Ambedkar's "Annihilation of Caste") and answers questions based solely on that content.

## Features
- Loads `speech.txt`.
- Splits text into chunks using CharacterTextSplitter.
- Creates embeddings with `sentence-transformers/all-MiniLM-L6-v2` (HuggingFaceEmbeddings).
- Stores embeddings locally in ChromaDB.
- Uses Ollama (Mistral 7B) as the local LLM for generation.
- Interactive CLI for Q&A.

## Requirements
- Python 3.8+
- Ollama installed locally with `ollama pull mistral` completed.
- All dependencies run locally; no API keys, accounts, or costs required.

## Setup

1. **Create and activate a virtual environment** (PowerShell example on Windows):

   ```powershell
   python -m venv .venv; .\.venv\Scripts\Activate.ps1
   ```

2. **Install Python dependencies**:

   ```powershell
   pip install -r requirements.txt
   ```

   **Note for Windows users**: If TensorFlow installation fails via pip (common on Windows due to DLL issues), install TensorFlow via conda:
   ```powershell
   conda install tensorflow-cpu
   ```
   Then, retry `pip install -r requirements.txt` for the rest.

3. **Install Ollama**:
   - Download and install Ollama from https://ollama.ai/ (supports Windows, macOS, Linux).
   - For Linux/macOS, you can use the quick installer:
     ```bash
     curl -fsSL https://ollama.ai/install.sh | sh
     ```

4. **Pull the required models** (run once):
   ```powershell
   ollama pull mistral
   ```
   (Optional: `ollama pull nomic-embed-text` if you want to experiment with Ollama embeddings, but not required for this task.)

## Usage

- **To build the Chroma index and start the interactive CLI** (first run or after changes to speech.txt):
  ```powershell
  python main.py --rebuild
  ```

- **To reuse an existing Chroma index** (faster subsequent runs):
  ```powershell
  python main.py
  ```

- **To specify a different Ollama model** (if you have others pulled):
  ```powershell
  python main.py --model mistral
  ```

## Notes & Manual Controls
- ChromaDB is set up automatically in the code; no manual configuration needed. It stores data in the `chroma_db` folder by default.
- To force re-indexing, remove the `chroma_db` folder or run with `--rebuild`.
- Embeddings are generated locally by HuggingFace sentence-transformers; model weights are downloaded on first run.
- Ollama must be running locally (start the Ollama app or daemon) and have the Mistral model pulled. The script uses the local Ollama client (no API keys).
- On Windows, if `faiss` installation fails, Chroma will work without it but may use alternatives for performance.

## Troubleshooting
- **TensorFlow DLL errors on Windows**: Ensure TensorFlow is installed correctly. Use `conda install tensorflow-cpu` if pip fails. Restart your terminal/session after installation.
- **Memory/CPU errors with transformers**: The model is lightweight, but if issues arise, run on a machine with more RAM or consider a smaller model (though this meets the task requirements).
- **Ollama not responding**: Ensure Ollama is running and the model is pulled. Check with `ollama list`.
- **ChromaDB issues**: Delete the `chroma_db` folder and rerun with `--rebuild`.

## Security & Privacy
- Everything runs locally (embeddings, vector store, LLM). No data is sent to external services.

## Files in this repo
- `speech.txt` - The provided speech excerpt from Dr. B.R. Ambedkar.
- `main.py` - The CLI script implementing the RAG pipeline.
- `requirements.txt` - Python dependencies.
- `README.md` - This file.
- `TODO.md` - Setup checklist.

## Next steps / Improvements
- Add unit tests for the embedding/indexing step.
- Add a simple web UI.
- Add source attribution to show which chunk(s) supported an answer.

Enjoy building with Ambedkar's wisdom!
