import logging
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.config import get_settings
from app.core.logging import setup_logging

logger = logging.getLogger(__name__)

MAX_BODY_BYTES = 64 * 1024  # no request the API needs is anywhere near this

WEB_DIR = Path(__file__).resolve().parent / "web"
# The page loads only its own script and styles: no inline script, nothing from other sites. So
# even if untrusted text (code, an answer) reached the page as markup, it could not run.
PAGE_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; frame-ancestors 'none'; base-uri 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


def create_app() -> FastAPI:
    settings = get_settings()
    setup_logging(settings.log_level)

    app = FastAPI(title="CodeSense AI", version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.middleware("http")
    async def limit_request_size(request: Request, call_next):
        """Refuse an oversized body before reading it. This checks the Content-Length header only,
        so a request that omits that header is not measured here."""
        declared = request.headers.get("content-length", "")
        if declared.isdigit() and int(declared) > MAX_BODY_BYTES:
            return JSONResponse(
                status_code=413,
                content={"detail": f"Request body is larger than {MAX_BODY_BYTES} bytes"},
            )
        return await call_next(request)

    @app.get("/", include_in_schema=False)
    def home() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html", headers=PAGE_HEADERS)

    app.mount("/static", StaticFiles(directory=WEB_DIR / "static"), name="static")
    app.include_router(router)
    logger.info("CodeSense AI app created")
    return app


app = create_app()
