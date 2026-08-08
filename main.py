from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel


app = FastAPI(
    title="RAG Knowledge Assistant"
)


class ChatRequest(BaseModel):

    question: str


    mode: str = "rag"



class ChatResponse(BaseModel):

    answer: str

    sources: list[str] = []



@app.post("/chat")
async def chat(req: ChatRequest):

    return ChatResponse(

        answer=f"You asked: {req.question}",

        sources=[]

    )



@app.get("/health")
async def health():

    return {
        "status":"running"
    }