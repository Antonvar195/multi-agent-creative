from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path
from typing import List

import google.generativeai as genai
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from agents.orchestrator import OrchestratorAgent
from config import settings
from models import GenerationRequest, GenerationResult, SessionLog
from sessions.db import get_session, init_db, list_sessions, save_session

app = FastAPI(title="Creative Generation System", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event() -> None:
    init_db()
    if settings.GEMINI_API_KEY:
        genai.configure(api_key=settings.GEMINI_API_KEY)


@app.get("/health")
async def health_check() -> dict:
    return {"status": "ok", "version": "1.0.0"}


@app.post("/generate", response_model=GenerationResult)
async def generate(request: GenerationRequest) -> GenerationResult:
    session_id = request.session_id or str(uuid.uuid4())
    request = request.model_copy(update={"session_id": session_id})

    log = SessionLog(
        session_id=session_id,
        request=request,
        status="pending",
        created_at=datetime.utcnow(),
        updated_at=datetime.utcnow(),
    )
    save_session(log)

    orchestrator = OrchestratorAgent(settings)
    try:
        result = await orchestrator.run(request)
        log = log.model_copy(
            update={
                "result": result,
                "status": "completed",
                "updated_at": datetime.utcnow(),
            }
        )
        save_session(log)
        return result
    except Exception as exc:
        log = log.model_copy(
            update={
                "status": "error",
                "error": str(exc),
                "updated_at": datetime.utcnow(),
            }
        )
        save_session(log)
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/sessions", response_model=List[SessionLog])
async def get_sessions() -> List[SessionLog]:
    return list_sessions()


@app.get("/sessions/{session_id}", response_model=SessionLog)
async def get_session_by_id(session_id: str) -> SessionLog:
    session = get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return session


@app.get("/output/{session_id}/{filename}")
async def serve_output(session_id: str, filename: str) -> FileResponse:
    file_path = settings.OUTPUT_DIR / session_id / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(str(file_path))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
