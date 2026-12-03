"""CapacityCast HTTP API + dashboard.  Run: uvicorn capacitycast.api:app --port 8407"""

from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from . import __version__
from .forecast import ForecastError, analyze

HERE = Path(__file__).resolve().parent
SAMPLES = {"storage-60d": HERE / "samples" / "storage-60d.csv"}
MAX_BODY = 20_000_000

app = FastAPI(title="CapacityCast", version=__version__, description="Disk and storage capacity forecasting.")


@app.middleware("http")
async def guard(request: Request, call_next):
    length = request.headers.get("content-length")
    if length and length.isdigit() and int(length) > MAX_BODY:
        return JSONResponse({"detail": "request is too large (max 20 MB)"}, status_code=413)
    response: Response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    if request.url.path == "/":
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; img-src 'self' data:"
        )
    return response


class ForecastRequest(BaseModel):
    sample: Literal["storage-60d"] | None = "storage-60d"
    csv: str | None = Field(default=None, max_length=MAX_BODY)
    horizon_days: int = Field(default=120, ge=7, le=365)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.get("/api/samples")
def samples() -> list[str]:
    return list(SAMPLES)


@app.post("/api/forecast")
def forecast_endpoint(body: ForecastRequest) -> dict:
    if body.csv:
        text, source = body.csv, "upload"
    elif body.sample:
        text, source = SAMPLES[body.sample].read_text(encoding="utf-8"), f"sample '{body.sample}'"
    else:
        raise HTTPException(422, "send 'csv' or 'sample'")
    try:
        res = analyze(text, body.horizon_days)
    except ForecastError as exc:
        raise HTTPException(422, str(exc)) from exc
    res["source"] = source
    return res


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(HERE / "static" / "index.html")
