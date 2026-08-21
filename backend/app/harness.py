from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Awaitable, Callable

from .config import Settings
from .generation import generate_answer, grounding_score
from .guardrails import evidence_confidence, unsafe_reason
from .models import LatencyTrace, PipelineStage, RagRequest, RagResponse
from .retrieval import HybridRetriever


def detect_language(text: str) -> str:
    ranges = (
        ("hi", 0x0900, 0x097F),
        ("bn", 0x0980, 0x09FF),
        ("pa", 0x0A00, 0x0A7F),
        ("gu", 0x0A80, 0x0AFF),
        ("or", 0x0B00, 0x0B7F),
        ("ta", 0x0B80, 0x0BFF),
        ("te", 0x0C00, 0x0C7F),
        ("kn", 0x0C80, 0x0CFF),
        ("ml", 0x0D00, 0x0D7F),
        ("ur", 0x0600, 0x06FF),
    )
    counts = {language: 0 for language, _, _ in ranges}
    for character in text:
        codepoint = ord(character)
        for language, start, end in ranges:
            if start <= codepoint <= end:
                counts[language] += 1
    language, count = max(counts.items(), key=lambda item: item[1])
    return language if count else "en"


class RagHarness:
    def __init__(self, settings: Settings, retriever: HybridRetriever) -> None:
        self.settings = settings
        self.retriever = retriever

    async def _retrieve_with_retry(self, request: RagRequest, language: str):
        error: Exception | None = None
        for attempt in range(2):
            try:
                return await self.retriever.search(
                    request.query,
                    strategy=request.strategy,
                    language=language,
                    limit=5,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - retry boundary must normalize provider failures
                error = exc
                if attempt == 0:
                    await asyncio.sleep(0.04)
        raise RuntimeError("retrieval failed after retry") from error

    async def run(
        self,
        request: RagRequest,
        *,
        stt_finalize_ms: float | None = None,
        on_stage: Callable[[PipelineStage], Awaitable[None]] | None = None,
    ) -> RagResponse:
        async def emit(stage: PipelineStage) -> None:
            if on_stage:
                await on_stage(stage)

        trace_id = uuid.uuid4().hex
        started = time.perf_counter()
        effective_stt_ms = (
            stt_finalize_ms if stt_finalize_ms is not None else request.stt_finalize_ms
        )

        def finish_latency(latency: LatencyTrace) -> LatencyTrace:
            latency.stt_finalize = effective_stt_ms
            latency.rag_total = (time.perf_counter() - started) * 1000
            latency.total = latency.rag_total + (effective_stt_ms or 0)
            return latency

        states = [PipelineStage.RETRIEVING]
        await emit(PipelineStage.RETRIEVING)
        language = (
            detect_language(request.query)
            if request.language in {None, "unknown", "auto"}
            else request.language
        )

        unsafe = unsafe_reason(request.query)
        if unsafe:
            await emit(PipelineStage.VERIFYING)
            await emit(PipelineStage.COMPLETE)
            return RagResponse(
                answer="NO SIGNAL",
                language=language,
                grounded=False,
                confidence=0,
                signal="none",
                reason=unsafe,
                sources=[],
                latency=finish_latency(LatencyTrace()),
                trace_id=trace_id,
                states=[PipelineStage.VERIFYING, PipelineStage.COMPLETE],
            )

        try:
            async with asyncio.timeout(self.settings.request_timeout_ms / 1000):
                sources, latency = await self._retrieve_with_retry(request, language)
                confidence = evidence_confidence(sources)
                latency.stt_finalize = effective_stt_ms
                if confidence < self.settings.low_evidence_threshold:
                    await emit(PipelineStage.VERIFYING)
                    await emit(PipelineStage.COMPLETE)
                    finish_latency(latency)
                    return RagResponse(
                        answer="NO SIGNAL",
                        language=language,
                        grounded=False,
                        confidence=confidence,
                        signal="none",
                        reason="The indexed evidence isn't strong enough to answer this reliably.",
                        sources=sources,
                        latency=latency,
                        trace_id=trace_id,
                        states=states + [PipelineStage.VERIFYING, PipelineStage.COMPLETE],
                    )

                states.append(PipelineStage.GENERATING)
                await emit(PipelineStage.GENERATING)
                generation_start = time.perf_counter()
                answer = await generate_answer(request.query, sources, self.settings)
                latency.generation = (time.perf_counter() - generation_start) * 1000
                if answer == "NO_SIGNAL":
                    await emit(PipelineStage.VERIFYING)
                    await emit(PipelineStage.COMPLETE)
                    finish_latency(latency)
                    return RagResponse(
                        answer="NO SIGNAL",
                        language=language,
                        grounded=False,
                        confidence=confidence,
                        signal="none",
                        reason="The generator found no supported answer in the selected context.",
                        sources=sources,
                        latency=latency,
                        trace_id=trace_id,
                        states=states + [PipelineStage.VERIFYING, PipelineStage.COMPLETE],
                    )

                states.append(PipelineStage.VERIFYING)
                await emit(PipelineStage.VERIFYING)
                grounding_start = time.perf_counter()
                support = grounding_score(answer, sources)
                latency.grounding_check = (time.perf_counter() - grounding_start) * 1000
                grounded = support >= 0.62
                finish_latency(latency)
                if not grounded:
                    await emit(PipelineStage.COMPLETE)
                    return RagResponse(
                        answer="NO SIGNAL",
                        language=language,
                        grounded=False,
                        confidence=min(confidence, support),
                        signal="none",
                        reason="The generated answer could not be fully grounded in the retrieved passages.",
                        sources=sources,
                        latency=latency,
                        trace_id=trace_id,
                        states=states + [PipelineStage.COMPLETE],
                    )

                await emit(PipelineStage.COMPLETE)
                return RagResponse(
                    answer=answer,
                    language=language,
                    grounded=True,
                    confidence=min(1.0, confidence * 0.7 + support * 0.3),
                    signal="found",
                    reason=None,
                    sources=sources,
                    latency=latency,
                    trace_id=trace_id,
                    states=states + [PipelineStage.COMPLETE],
                )
        except TimeoutError:
            await emit(PipelineStage.COMPLETE)
            latency = finish_latency(LatencyTrace())
            return RagResponse(
                answer="NO SIGNAL",
                language=language,
                grounded=False,
                confidence=0,
                signal="none",
                reason="The request timed out before the pipeline could produce a verified answer.",
                sources=[],
                latency=latency,
                trace_id=trace_id,
                states=states + [PipelineStage.COMPLETE],
            )
