# RAG Knowledge Assistant

An AI-powered **Retrieval-Augmented Generation (RAG)** knowledge assistant that uses a PDF document as its knowledge source.

The project extracts text from a PDF, splits the text into chunks, converts the chunks into embeddings using `all-MiniLM-L6-v2`, stores the embeddings in FAISS, retrieves relevant chunks for a user's question, and uses the local **Mistral** model through **Ollama** to generate an answer.

The project also provides a **FastAPI** `/chat` endpoint for interacting with the RAG system.

---

## Project Architecture

```text
                         PDF DOCUMENT
                              |
                              v
                        chunking.py
                              |
                              v
                         Text Chunks
                              |
                              v
                       embedding.py
                              |
                              v
                    SentenceTransformer
                    all-MiniLM-L6-v2
                              |
                              v
                            FAISS
                              |
                 +------------+------------+
                 |                         |
                 v                         v
            store.faiss                store.pkl
          Vector Index              Text Chunks
                 |                         |
                 +------------+------------+
                              |
                              v
                         retrieve.py
                              |
                              v
                     Relevant Chunks
                              |
                              v
                           rag.py
                              |
                              v
                       Ollama + Mistral
                              |
                              v
                         Final Answer
                              |
                              v
                          main.py
                              |
                              v
                           FastAPI
                              |
                              v
                         /chat API
```

---

## Features

* PDF text extraction
* Text chunking with overlapping chunks
* Sentence Transformer embeddings
* FAISS vector similarity search
* Local Mistral LLM using Ollama
* Retrieval-Augmented Generation
* Source chunk retrieval
* FastAPI REST API
* Health-check endpoint
* Local vector database storage

---

## Technologies Used

| Technology            | Purpose                         |
| --------------------- | ------------------------------- |
| Python                | Main programming language       |
| PyMuPDF               | Extract text from PDF files     |
| Sentence Transformers | Generate text embeddings        |
| all-MiniLM-L6-v2      | Embedding model                 |
| FAISS                 | Vector similarity search        |
| Ollama                | Run the local LLM               |
| Mistral               | Language model                  |
| LangChain             | Prompt and LLM integration      |
| FastAPI               | REST API                        |
| Pydantic              | API request/response validation |

---

## Project Structure

```text
rag-knowledge-assistant/
│
├── chunking.py
├── embedding.py
├── create_store.py
├── retrieve.py
├── rag.py
├── main.py
├── ollamma.py
├── README.md
├── .gitignore
│
├── store.faiss       # Generated locally
└── store.pkl         # Generated locally
```

### File Descriptions

#### `chunking.py`

Loads the PDF and extracts its text.

It also divides the document into overlapping chunks.

```text
PDF
 ↓
Text
 ↓
Chunks
```

#### `embedding.py`

Creates embeddings for the document chunks and stores them in a FAISS index.

It also provides functions for:

* Adding chunks
* Searching chunks
* Saving the vector database
* Loading the vector database

#### `create_store.py`

Builds the vector database from the selected PDF.

It creates:

```text
store.faiss
store.pkl
```

#### `retrieve.py`

Tests semantic retrieval from the FAISS vector database.

#### `rag.py`

Connects:

```text
Question
 ↓
FAISS Retrieval
 ↓
Context
 ↓
Mistral
 ↓
Answer
```

#### `main.py`

Provides the FastAPI application and exposes the `/chat` and `/health` endpoints.

#### `ollamma.py`

Contains the Ollama/Mistral LLM test or integration code.

---

# Installation

## 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/rag-knowledge-assistant.git
```

Move into the project:

```bash
cd rag-knowledge-assistant
```

---

## 2. Create a Python virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

If you are using Git Bash:

```bash
source venv/Scripts/activate
```

---

## 3. Install Python dependencies

Install the required packages:

```bash
pip install fastapi uvicorn
pip install pymupdf
pip install sentence-transformers
pip install faiss-cpu
pip install numpy
pip install langchain
pip install langchain-core
pip install langchain-community
pip install langchain-ollama
```

---

# Ollama Setup

This project uses Ollama to run the Mistral model locally.

Install Ollama on your computer and make sure the Ollama service is running.

Then download Mistral:

```bash
ollama pull mistral
```

Check that the model is available:

```bash
ollama list
```

You should see:

```text
mistral
```

Test the model:

```bash
ollama run mistral
```

Then ask:

```text
What is machine learning?
```

If Mistral responds, Ollama is ready.

---

# Prepare the PDF

Place the PDF you want to use as the knowledge source on your computer.

The current project uses:

```text
Hands-On-Machine-Learning-with-Scikit-Learn-and-TensorFlow.pdf
```

Update the PDF path inside `create_store.py` if your PDF is stored somewhere else.

Example:

```python
pdf_path = r"C:\Users\kanth\Desktop\Hands-On-Machine-Learning-with-Scikit-Learn-and-TensorFlow.pdf"
```

---

# Create the Vector Database

Before running the RAG system, create the FAISS vector database.

Run:

```bash
python create_store.py
```

This performs:

```text
PDF
 ↓
Text extraction
 ↓
Chunking
 ↓
Embeddings
 ↓
FAISS
```

It creates:

```text
store.faiss
store.pkl
```

These files are generated locally and are excluded from GitHub using `.gitignore`.

---

# Test Retrieval

After creating the vector database, test retrieval:

```bash
python retrieve.py
```

The program searches the vector database and displays the most relevant document chunks.

Example:

```text
Query:
How does FAISS search work?

Retrieved Results

Result 1
Similarity score: ...

Result 2
Similarity score: ...

Result 3
Similarity score: ...
```

---

# Run the RAG System

Run:

```bash
python rag.py
```

The RAG system performs:

```text
User Question
      |
      v
Embedding
      |
      v
FAISS Search
      |
      v
Relevant Chunks
      |
      v
RAG Prompt
      |
      v
Mistral
      |
      v
Answer
```

Example question:

```text
What is machine learning?
```

The system retrieves relevant chunks from the PDF and provides them as context to Mistral.

---

# Run FastAPI

Start the FastAPI server with:

```bash
uvicorn main:app --reload
```

The server will normally start at:

```text
http://127.0.0.1:8000
```

---

# FastAPI Documentation

FastAPI automatically provides interactive API documentation.

Open the Swagger UI in your browser:

```text
http://127.0.0.1:8000/docs
```

You can use the `/chat` endpoint directly from the Swagger interface.

---

# Health Check

The project provides:

```text
GET /health
```

Example response:

```json
{
  "status": "running"
}
```

---

# Chat API

The project provides:

```text
POST /chat
```

Example request:

```json
{
  "question": "What is machine learning?",
  "mode": "rag"
}
```

The RAG system processes the question and retrieves relevant information from the document.

Example response:

```json
{
  "answer": "Machine learning is ...",
  "sources": [
    "Relevant document chunk 1...",
    "Relevant document chunk 2..."
  ]
}
```

---

# Complete Workflow

The complete project workflow is:

```text
1. PDF Document
       |
       v
2. Text Extraction
       |
       v
3. Text Chunking
       |
       v
4. Embedding Generation
       |
       v
5. FAISS Vector Database
       |
       v
6. User Question
       |
       v
7. Semantic Search
       |
       v
8. Relevant Context
       |
       v
9. Mistral / Ollama
       |
       v
10. Generated Answer
       |
       v
11. FastAPI Response
```

---

# Important Files

The following files are generated locally and should not normally be committed to GitHub:

```text
store.faiss
store.pkl
```

They can be recreated by running:

```bash
python create_store.py
```

Python cache files are also ignored:

```text
__pycache__/
*.pyc
```

---

# Troubleshooting

## `ModuleNotFoundError`

If Python reports:

```text
ModuleNotFoundError
```

install the missing package using:

```bash
pip install package-name
```

For example:

```bash
pip install langchain-community
```

---

## `store.faiss not found`

If you get:

```text
could not open store.faiss for reading
```

create the vector database first:

```bash
python create_store.py
```

Then check:

```bash
ls store.faiss store.pkl
```

---

## Ollama connection error

Make sure Ollama is running and that Mistral is installed:

```bash
ollama list
```

If necessary:

```bash
ollama pull mistral
```

Test:

```bash
ollama run mistral
```

---

# Future Improvements

Possible future improvements include:

* Web-based chat interface
* Multiple PDF support
* Document upload through FastAPI
* Conversation history
* Better source citations
* Streaming responses
* Authentication
* Docker deployment
* Cloud deployment
* More advanced retrieval techniques
* Metadata filtering

---

# Project Status

The current project successfully implements the core RAG pipeline:

```text
PDF → Chunking → Embeddings → FAISS → Retrieval → Mistral → FastAPI
```

The system is designed to answer questions using information retrieved from the selected document.

```
```
