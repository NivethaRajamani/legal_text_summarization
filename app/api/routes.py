from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool

from ..config import get_settings
from ..core.preprocessing import decode_upload
from ..core.samples import SAMPLE_CONTRACT
from ..schemas import DryRunRequest, SummarizeRequest, SummarizeResponse

router = APIRouter(prefix="/api")


def get_summarizer(request: Request):
    summarizer = getattr(request.app.state, "summarizer", None)
    if summarizer is None:
        raise HTTPException(503, "The model is not loaded yet. Check the server log and try again.")
    return summarizer


@router.get("/health")
def health(request: Request):
    summ = getattr(request.app.state, "summarizer", None)
    return {"status": "ok" if summ else "model_not_loaded", "model_loaded": summ is not None}


@router.get("/model-info")
def model_info(summarizer=Depends(get_summarizer)):
    return summarizer.info()


@router.get("/sample")
def sample():
    return {"text": SAMPLE_CONTRACT}


@router.post("/summarize", response_model=SummarizeResponse)
def summarize(req: SummarizeRequest, summarizer=Depends(get_summarizer)):
    try:
        return summarizer.summarize(req.text, guard=req.guard, long_mode=req.long_mode, ratio=req.compression)
    except ValueError as exc:
        raise HTTPException(422, str(exc))


@router.post("/summarize-file", response_model=SummarizeResponse)
async def summarize_file(file: UploadFile = File(...), long_mode: str = Form("truncate"),
                         guard: bool = Form(True), compression: Optional[float] = Form(None),
                         summarizer=Depends(get_summarizer)):
    if long_mode not in ("truncate", "chunk"):
        raise HTTPException(422, "long_mode must be 'truncate' or 'chunk'.")
    if compression is not None and not 0.03 <= compression <= 0.6:
        raise HTTPException(422, "compression must be between 0.03 and 0.6.")
    settings = get_settings()
    try:
        text = decode_upload(await file.read(settings.max_upload_bytes + 1), settings.max_upload_bytes)
        return await run_in_threadpool(summarizer.summarize, text, guard, long_mode, compression)
    except ValueError as exc:
        raise HTTPException(422, str(exc))


@router.post("/dry-run")
def dry_run(req: DryRunRequest, summarizer=Depends(get_summarizer)):
    try:
        return summarizer.dry_run(req.text, req.steps)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
