# Setup Steps for AmbedkarGPT-Intern-Task

## 1. Environment Setup
- [ ] Create and activate a virtual environment (e.g., `python -m venv .venv; .\.venv\Scripts\Activate.ps1` on Windows).
- [ ] Install Python dependencies: `pip install -r requirements.txt`.
- [ ] If TensorFlow installation fails via pip on Windows, install via conda: `conda install tensorflow-cpu`.

## 2. Ollama Setup
- [ ] Install Ollama (download from https://ollama.ai/ for Windows).
- [ ] Pull the Mistral model: `ollama pull mistral`.
- [ ] Pull the embedding model (if needed, but not required for this task): `ollama pull nomic-embed-text` (optional).

## 3. Code Execution
- [ ] Run the script to build ChromaDB and start Q&A: `python main.py --rebuild`.
- [ ] Test the interactive CLI by asking questions based on speech.txt.

## 4. Verification
- [ ] Ensure ChromaDB directory is created and populated.
- [ ] Confirm answers are generated based on the speech content.
- [ ] If issues, check Ollama is running and models are pulled.

## Notes
- ChromaDB is set up automatically in the code; no manual configuration needed.
- All components run locally; no API keys required.
