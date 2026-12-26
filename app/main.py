"""
Entry point aplikasi FastAPI: IT Helpdesk Assistant.

Alur endpoint utama:
  1. Menerima pertanyaan/permintaan dari user
  2. Meneruskan ke router (router.py) untuk menentukan intent
  3. Router memanggil RAG (rag.py) atau tool (tools.py) sesuai intent
  4. Mengembalikan response terstruktur (status, intent, data) ke client
"""

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, StringConstraints

from app.rag import LLMServiceError, build_index
from app.router import handle_query

logging.basicConfig(level=logging.INFO, format="%(levelname)s [%(name)s] %(message)s")
# Log internal library dibatasi supaya jejak routing mudah dibaca
for noisy_logger in ("httpx", "httpx2", "google_genai.models"):
    logging.getLogger(noisy_logger).setLevel(logging.WARNING)
logger = logging.getLogger("helpdesk.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Membangun index FAISS satu kali saat startup, bukan di setiap request."""
    try:
        await asyncio.to_thread(build_index)
    except LLMServiceError as exc:
        # Aplikasi tetap hidup: cek status tiket tidak membutuhkan LLM, dan index
        # akan dicoba dibangun lagi pada pertanyaan FAQ berikutnya.
        logger.error("Index FAISS belum dapat dibangun: %s", exc)
    yield


app = FastAPI(title="IT Helpdesk Assistant API", lifespan=lifespan)


class AskRequest(BaseModel):
    query: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)
    ]


class AskResponse(BaseModel):
    status: str
    intent: str
    data: str


def error_response(status_code: int, intent: str, message: str) -> JSONResponse:
    """Response error memakai struktur yang sama dengan response sukses."""
    body = AskResponse(status="error", intent=intent, data=message)
    return JSONResponse(status_code=status_code, content=body.model_dump())


@app.exception_handler(RequestValidationError)
async def handle_invalid_request(request: Request, exc: RequestValidationError):
    return error_response(
        422,
        "unknown",
        "Request tidak valid. Kirim JSON dengan field 'query' berisi teks 1-1000 karakter.",
    )


@app.get("/health")
async def health():
    """Endpoint sederhana untuk memastikan service berjalan."""
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest):
    """
    Endpoint utama. Menerima pertanyaan informasi/kebijakan ATAU permintaan cek status
    tiket, lalu meneruskannya ke router untuk diproses.
    """
    try:
        result = await handle_query(request.query)
    except LLMServiceError as exc:
        # Hanya jalur RAG yang dapat sampai ke sini; kegagalan LLM saat deteksi intent
        # sudah ditangani router dengan baseline keyword.
        logger.error("Layanan LLM gagal: %s", exc)
        return error_response(
            503,
            "faq",
            "Layanan AI sedang tidak dapat diakses. Silakan coba beberapa saat lagi.",
        )
    except Exception:
        logger.exception("Error tak terduga saat memproses /ask")
        return error_response(500, "unknown", "Terjadi kesalahan internal pada server.")
    return AskResponse(**result)
