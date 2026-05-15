from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ingestion_pipeline import ingest_pdf_bytes
from retrieval_pipeline import ask_question, reset_vectorstore_cache

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="Resume RAG")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_index():
    return FileResponse(STATIC_DIR / "index.html")


class AskBody(BaseModel):
    question: str = Field(..., min_length=1)
    session_id: str = Field(default="default", min_length=1)


@app.post("/api/ask")
def api_ask(body: AskBody):
    answer = ask_question(body.question.strip(), session_id=body.session_id.strip())
    return {"answer": answer}


@app.post("/api/upload")
async def api_upload(file: UploadFile = File(...)):
    name = (file.filename or "").lower()
    if not name.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a PDF file.")
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file.")
    try:
        meta = ingest_pdf_bytes(data, file.filename or "resume.pdf")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    reset_vectorstore_cache()
    return {"ok": True, **meta}
