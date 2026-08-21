from __future__ import annotations

import asyncio
import json
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from .config import get_settings
from .harness import RagHarness
from .models import LabRequest, LabResponse, LabStrategyResult, RagRequest, RagResponse, Readiness
from .retrieval import HybridRetriever
from .stt import stream_sarvam

settings = get_settings()
retriever: HybridRetriever | None = None
harness: RagHarness | None = None
retriever_error: str | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global retriever, harness, retriever_error
    try:
        retriever = await asyncio.to_thread(HybridRetriever, settings)
        harness = RagHarness(settings, retriever)
        retriever_error = None
    except Exception as exc:  # noqa: BLE001 - readiness must expose missing production dependencies
        retriever = None
        harness = None
        retriever_error = str(exc)
    try:
        yield
    finally:
        if retriever is not None:
            await asyncio.to_thread(retriever.close)


app = FastAPI(
    title="SIGNAL API",
    version="1.0.0",
    description="Fast, multilingual, measurable and transparent RAG.",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.frontend_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-Trace-ID"],
)

request_windows: dict[str, deque[float]] = defaultdict(deque)


@app.middleware("http")
async def rate_limit(request: Request, call_next):
    if request.url.path in {"/healthz", "/readyz"}:
        return await call_next(request)
    now = time.monotonic()
    client = request.client.host if request.client else "unknown"
    window = request_windows[client]
    while window and window[0] < now - 60:
        window.popleft()
    if len(window) >= settings.rate_limit_per_minute:
        return JSONResponse(
            status_code=429,
            content={"detail": "Rate limit reached. Try again in a moment."},
            headers={"Retry-After": "60"},
        )
    window.append(now)
    return await call_next(request)


@app.get("/healthz")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/readyz", response_model=Readiness)
async def ready(response: Response) -> Readiness:
    details: list[str] = []
    if retriever is None:
        details.append(f"Retrieval unavailable: {retriever_error or 'pipeline is warming'}")
    if not settings.sarvam_api_key:
        details.append("SARVAM_API_KEY is missing; the required voice pipeline is unavailable.")
    available = retriever is not None and bool(settings.sarvam_api_key)
    if not available:
        response.status_code = 503
    return Readiness(
        status="ready" if available else "unavailable",
        retrieval=retriever.backend if retriever is not None else "unavailable",
        embeddings="onnx_multilingual" if retriever is not None else "unavailable",
        stt="configured" if settings.sarvam_api_key else "missing_key",
        generation="remote" if settings.generation_api_key else "extractive",
        details=details,
    )


@app.post("/api/v1/rag/query", response_model=RagResponse)
async def query_rag(payload: RagRequest, request: Request) -> RagResponse:
    if harness is None:
        raise HTTPException(status_code=503, detail="Pipeline is warming")
    if await request.is_disconnected():
        raise HTTPException(status_code=499, detail="Client closed request")
    return await harness.run(payload)


@app.post("/api/v1/rag/stream")
async def stream_rag(payload: RagRequest):
    if harness is None:
        raise HTTPException(status_code=503, detail="Pipeline is warming")

    async def events():
        queue: asyncio.Queue[dict | None] = asyncio.Queue()

        async def on_stage(stage):
            await queue.put({"event": "stage", "stage": stage.value})

        async def execute():
            try:
                result = await harness.run(payload, on_stage=on_stage)
                await queue.put({"event": "result", "data": result.model_dump(mode="json")})
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - streaming boundary returns a safe typed error
                await queue.put(
                    {"event": "error", "message": "Pipeline failed safely.", "detail": type(exc).__name__}
                )
            finally:
                await queue.put(None)

        task = asyncio.create_task(execute())
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    return StreamingResponse(events(), media_type="text/event-stream")


@app.post("/api/v1/lab/compare", response_model=LabResponse)
async def compare_strategies(payload: LabRequest) -> LabResponse:
    if retriever is None:
        raise HTTPException(status_code=503, detail="Retriever is warming")
    import uuid

    async def run_strategy(strategy):
        started = time.perf_counter()
        results, _ = await retriever.search(
            payload.query, strategy=strategy, language=payload.language, limit=3
        )
        return LabStrategyResult(
            strategy=strategy,
            latency_ms=(time.perf_counter() - started) * 1000,
            results=results,
        )

    values = await asyncio.gather(*(run_strategy(strategy) for strategy in payload.strategies))
    return LabResponse(query=payload.query, trace_id=uuid.uuid4().hex, strategies=list(values))


@app.get("/api/v1/benchmarks/latest")
async def latest_benchmarks():
    if not settings.benchmark_path.exists():
        raise HTTPException(status_code=404, detail="No benchmark artifact found")
    return json.loads(settings.benchmark_path.read_text(encoding="utf-8"))


@app.get("/api/v1/benchmarks/voice/latest")
async def latest_voice_benchmarks():
    if not settings.voice_benchmark_path.exists():
        raise HTTPException(status_code=404, detail="No voice benchmark artifact found")
    return json.loads(settings.voice_benchmark_path.read_text(encoding="utf-8"))


@app.websocket("/ws/stt")
async def stt_socket(websocket: WebSocket):
    await stream_sarvam(websocket, settings)
