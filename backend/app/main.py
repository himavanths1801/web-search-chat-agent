from fastapi import FastAPI

from . import config  # noqa: F401  (loads .env)

app = FastAPI(title="Web Search Chat Agent")


@app.get("/health")
def health():
    return {"status": "ok"}
