from fastapi import APIRouter
from pydantic import BaseModel
from services.query_service import run_rag_pipeline_stream
from utils.result_formatter import _sanitize_katex_conflicts 
from pipelines.daily_pipeline import run_full_pipeline
from services.memory_service import memory_manager
from data.graph_db import graph
from typing import Optional
import logging
import traceback
from fastapi.responses import StreamingResponse
import json



router = APIRouter()

class QueryRequest(BaseModel):
    query: str
    session_id: Optional[str] = None


class SessionRequest(BaseModel):
    session_id: str



@router.post("/ask")
async def ask_query(request: QueryRequest):
    try:
        query = request.query.strip()
        session_id = request.session_id
        logging.info(f"Received query: {query} | Session ID: {session_id}")
        response, session_id = await run_rag_pipeline_stream(query, session_id)
        logging.info("Successfully processed query and generated response.")
        return {
            "query": query,
            "response": response,
            "session_id": session_id
        }
    except Exception as e:
        logging.error(f"Error processing query: {e}\n{traceback.format_exc()}")
        return {"query": request.query, "response": f"An error occurred: {e}", "session_id": request.session_id}




@router.post("/ask/stream")
async def ask_query_stream(request: QueryRequest):  
    """SSE streaming endpoint."""
    query = request.query.strip()
    session_id = request.session_id
    logging.info(f"Received streaming query: {query} | Session ID: {session_id}")
    if not session_id:
        session_id, _ = memory_manager.get_or_create_session()

    async def event_generator():
        try:
            yield f"data: {json.dumps({'event': 'session', 'session_id': session_id})}\n\n"
            async for chunk in run_rag_pipeline_stream(query, session_id):  

                if isinstance(chunk, dict):
                    safe_chunk = {k: _sanitize_katex_conflicts(str(v)) for k, v in chunk.items()}
                    payload = json.dumps(safe_chunk, ensure_ascii=False)
                else:
                    safe_text = _sanitize_katex_conflicts(str(chunk))
                    payload = json.dumps({"text": safe_text}, ensure_ascii=False)

                yield f"data: {payload}\n\n"
            yield f"data: {json.dumps({'done': True})}\n\n"
            
        except Exception as e:
            logging.error(f"Error in streaming generator: {e}\n{traceback.format_exc()}")
            yield f"data: {json.dumps({'error': 'Error streaming response'})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")




@router.post("/session/clear")
def clear_session(request: SessionRequest):
    memory_manager.clear_session(request.session_id)
    return {"message": f"Session {request.session_id} cleared successfully"}



@router.post("/session/delete")
def delete_session(request: SessionRequest):
    memory_manager.delete_session(request.session_id)
    return {"message": f"Session {request.session_id} deleted successfully"}



@router.get("/session/{session_id}/history")
def get_session_history(session_id: str):
    history = memory_manager.get_chat_history(session_id)
    return {
        "session_id": session_id,
        "history": history if history else "No conversation history found"
    }



@router.post("/session/new")
def create_new_session():
    session_id, _ = memory_manager.get_or_create_session()
    return {"session_id": session_id}



@router.get("/run-pipeline")
def run_pipeline():
    return run_full_pipeline()


@router.get("/health")
def health():
    return {"status": "ok"}

