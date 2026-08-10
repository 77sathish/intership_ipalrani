from fastapi import FastAPI
from pydantic import BaseModel

from chunking import load_text, chunk_text
from embedding import VectorStore
from langchain_ollama import OllamaLLM


# ==========================================
# 1. Create FastAPI application
# ==========================================

app = FastAPI(
    title="RAG Knowledge Assistant"
)


# ==========================================
# 2. Request and Response models
# ==========================================

class ChatRequest(BaseModel):
    question: str
    mode: str = "rag"


class ChatResponse(BaseModel):
    answer: str
    sources: list[str] = []


# ==========================================
# 3. Initialize RAG components
# ==========================================

print("Loading document...")

document_text = load_text(
    r"C:\Users\kanth\Desktop\Hands-On-Machine-Learning-with-Scikit-Learn-and-TensorFlow.pdf"
)

print("Creating chunks...")

document_chunks = chunk_text(
    document_text,
    chunk_size=500,
    overlap=100
)

print(
    f"Total chunks created: {len(document_chunks)}"
)


# ==========================================
# 4. Create vector store
# ==========================================

print("Creating embeddings...")

vector_store = VectorStore()

vector_store.add_chunks(
    document_chunks
)

print("Vector store ready!")


# ==========================================
# 5. Connect Ollama
# ==========================================

print("Connecting to Ollama...")

llm = OllamaLLM(
    model="mistral"
)

print("Ollama connected!")


# ==========================================
# 6. Chat endpoint
# ==========================================

@app.post("/chat")
async def chat(req: ChatRequest):

    # --------------------------------------
    # Step 1: Search relevant chunks
    # --------------------------------------

    relevant_chunks = vector_store.search(
        req.question,
        k=3
    )

    # --------------------------------------
    # Step 2: Check if anything was found
    # --------------------------------------

    if not relevant_chunks:

        return ChatResponse(
            answer="I could not find relevant information in the document.",
            sources=[]
        )


    # --------------------------------------
    # Step 3: Combine retrieved chunks
    # --------------------------------------

    context = "\n\n".join(
        relevant_chunks
    )


    # --------------------------------------
    # Step 4: Create RAG prompt
    # --------------------------------------

    prompt = f"""
You are a helpful AI assistant.

Answer the user's question using ONLY the
information provided in the context below.

If the answer cannot be found in the context,
say that the information is not available
in the document.

CONTEXT:
{context}

QUESTION:
{req.question}

ANSWER:
"""


    # --------------------------------------
    # Step 5: Ask Ollama
    # --------------------------------------

    answer = llm.invoke(
        prompt
    )


    # --------------------------------------
    # Step 6: Return answer + sources
    # --------------------------------------

    return ChatResponse(

        answer=answer,

        sources=relevant_chunks

    )


# ==========================================
# 7. Health check
# ==========================================

@app.get("/health")
async def health():

    return {
        "status": "running"
    }