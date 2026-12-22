"""FastAPI application factory.  Run with:  uvicorn app.main:app --port 8000"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .api.routes import router
from .config import get_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("precis")
STATIC_DIR = Path(__file__).parent / "static"


def create_app(load_model: bool = True) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if load_model:
            from .core.model_loader import load_model as _load
            from .core.summarizer import Summarizer
            settings = get_settings()
            model, tokenizer, device, source = _load(settings)
            app.state.summarizer = Summarizer(model, tokenizer, settings, device, source)
            log.info("Model ready on %s.", device)
        yield

    app = FastAPI(title="Precis - Legal Document Summariser",
                  description="Pretrained BART-large-CNN summarisation with a faithfulness guard.",
                  version="1.0.0", lifespan=lifespan)
    app.state.summarizer = None
    app.include_router(router)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.exception_handler(Exception)
    async def unhandled(_: Request, exc: Exception):
        log.exception("Unhandled error")
        return JSONResponse(status_code=500, content={"detail": f"Unexpected server error: {type(exc).__name__}"})

    return app


app = create_app()
