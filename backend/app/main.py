import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from . import config  # noqa: F401  (loads .env)
from .api import MAX_MESSAGE_CHARS, Services, router

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def create_app(services: Services | None = None) -> FastAPI:
    app = FastAPI(title="Web Search Chat Agent")
    app.state.services = services or Services()  # dependencies are built lazily

    @app.exception_handler(RequestValidationError)
    async def bad_request(request: Request, exc: RequestValidationError):
        # Friendly, fixed text: never echo the submitted body back.
        return JSONResponse(
            {"error": f"Please type a message (1 to {MAX_MESSAGE_CHARS} characters)."},
            status_code=422,
        )

    if config.FAKE_LLM:
        logging.getLogger(__name__).warning(
            "FAKE_LLM is on: replies are scripted demo output, not a real model."
        )

    @app.get("/health")
    def health():
        return {"status": "ok", "mode": "fake"} if config.FAKE_LLM else {"status": "ok"}

    app.include_router(router)
    return app


app = create_app()
