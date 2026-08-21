"""Measure speech-end-to-grounded-answer latency through the public application APIs."""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import math
import statistics
import tempfile
import time
import wave
from datetime import UTC, datetime
from pathlib import Path

import httpx
import websockets

from app.config import get_settings


def percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    index = (len(ordered) - 1) * quantile
    lower, upper = math.floor(index), math.ceil(index)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - index) + ordered[upper] * (index - lower)


def distribution(values: list[float]) -> dict[str, float]:
    return {
        "p50": percentile(values, 0.5),
        "p70": percentile(values, 0.7),
        "p100": max(values),
        "average": statistics.fmean(values),
        "min": min(values),
        "max": max(values),
    }


def normalized_characters(text: str) -> str:
    return "".join(character.casefold() for character in text if character.isalnum())


def edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for left_index, left_value in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_value in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[right_index] + 1,
                    previous[right_index - 1] + (left_value != right_value),
                )
            )
        previous = current
    return previous[-1]


def character_error_rate(expected: str, actual: str) -> float:
    expected_chars = normalized_characters(expected)
    actual_chars = normalized_characters(actual)
    return edit_distance(expected_chars, actual_chars) / max(len(expected_chars), 1)


def pcm_fixture(path: Path) -> tuple[bytes, int, int]:
    with wave.open(str(path), "rb") as handle:
        if handle.getnchannels() != 1 or handle.getsampwidth() != 2:
            raise ValueError(f"Fixture must be 16-bit mono WAV: {path}")
        rate = handle.getframerate()
        if rate != 16000:
            raise ValueError(f"Fixture must be 16 kHz: {path}")
        pcm = handle.readframes(handle.getnframes())
    last_voiced_byte = 0
    for offset in range(0, len(pcm), 2):
        sample = int.from_bytes(pcm[offset : offset + 2], "little", signed=True)
        if abs(sample) >= 500:
            last_voiced_byte = offset + 2
    return pcm + bytes(rate), rate, last_voiced_byte


async def run_fixture(
    fixture: dict, directory: Path, ws_url: str, api_url: str, realtime: bool
) -> dict:
    pcm, rate, last_voiced_byte = pcm_fixture(directory / fixture["file"])
    chunk_bytes = rate // 10 * 2
    transcript_future: asyncio.Future[tuple[str, float]] = asyncio.get_running_loop().create_future()
    audio_started = time.perf_counter()
    speech_ended: float | None = None
    async with websockets.connect(
        f"{ws_url.rstrip('/')}/ws/stt?language={fixture['bcp47']}",
        open_timeout=10,
        close_timeout=2,
    ) as socket:

        async def receive() -> None:
            async for raw in socket:
                message = json.loads(raw)
                if message.get("type") == "speech_event" and message.get("event") == "end":
                    await socket.send(json.dumps({"type": "flush"}))
                if message.get("type") == "transcript" and message.get("final"):
                    if not transcript_future.done():
                        transcript_future.set_result(
                            (str(message.get("transcript", "")), time.perf_counter())
                        )
                    return

        receiver = asyncio.create_task(receive())
        try:
            for offset in range(0, len(pcm), chunk_bytes):
                chunk = pcm[offset : offset + chunk_bytes]
                await socket.send(
                    json.dumps(
                        {"type": "audio", "data": base64.b64encode(chunk).decode("ascii")}
                    )
                )
                if speech_ended is None and offset + len(chunk) >= last_voiced_byte:
                    speech_ended = time.perf_counter()
                if realtime:
                    await asyncio.sleep(len(chunk) / 2 / rate)
            transcript, transcript_at = await asyncio.wait_for(transcript_future, timeout=10)
        finally:
            receiver.cancel()
            await asyncio.gather(receiver, return_exceptions=True)
    speech_ended = speech_ended or audio_started
    stt_ms = (transcript_at - speech_ended) * 1000
    async with httpx.AsyncClient(timeout=15) as client:
        response = await client.post(
            f"{api_url.rstrip('/')}/api/v1/rag/query",
            json={
                "query": transcript,
                "language": fixture["language"],
                "strategy": "hybrid",
                "stt_finalize_ms": stt_ms,
            },
        )
        response.raise_for_status()
        result = response.json()
    answered_at = time.perf_counter()
    return {
        "file": fixture["file"],
        "language": fixture["language"],
        "transcript": transcript,
        "cer": character_error_rate(fixture["expected_transcript"], transcript),
        "stt_finalize_ms": stt_ms,
        "rag_ms": float(result["latency"]["rag_total"]),
        "speech_end_to_answer_ms": (answered_at - speech_ended) * 1000,
        "audio_start_to_answer_ms": (answered_at - audio_started) * 1000,
        "grounded": bool(result["grounded"]),
        "signal": result["signal"],
    }


async def run(args: argparse.Namespace) -> dict:
    settings = get_settings()
    directory = settings.root_dir / "benchmarks" / "voice-fixtures"
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    fixtures = manifest["fixtures"][: args.samples]
    for index in range(args.warmups):
        await run_fixture(
            fixtures[index % len(fixtures)], directory, args.ws_url, args.api_url, args.realtime
        )
    rows = []
    for index, fixture in enumerate(fixtures, start=1):
        rows.append(
            await run_fixture(fixture, directory, args.ws_url, args.api_url, args.realtime)
        )
        print(f"voice benchmark {index}/{len(fixtures)}", flush=True)
    stt = [row["stt_finalize_ms"] for row in rows]
    rag = [row["rag_ms"] for row in rows]
    end_to_end = [row["speech_end_to_answer_ms"] for row in rows]
    from_start = [row["audio_start_to_answer_ms"] for row in rows]
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "status": "complete",
        "sample_count": len(rows),
        "languages": sorted({row["language"] for row in rows}),
        "latency_ms": {
            "stt_finalize": distribution(stt),
            "online_rag": distribution(rag),
            "speech_end_to_answer": distribution(end_to_end),
            "audio_start_to_answer": distribution(from_start),
        },
        "quality": {
            "mean_cer": statistics.fmean(row["cer"] for row in rows),
            "grounded_rate": statistics.fmean(row["grounded"] for row in rows),
        },
        "target": {"metric": "speech_end_to_answer.p100", "limit_ms": 200},
        "target_met": max(end_to_end) < 200,
        "methodology": {
            "audio_streamed_realtime": args.realtime,
            "warmups_excluded": args.warmups,
            "tts_generator": manifest["generator"],
        },
        "runs": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-url", default="http://localhost:8000")
    parser.add_argument("--ws-url", default="ws://localhost:8000")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--warmups", type=int, default=20)
    parser.add_argument(
        "--no-realtime", dest="realtime", action="store_false", help="Diagnostic only"
    )
    parser.set_defaults(realtime=True)
    args = parser.parse_args()
    payload = asyncio.run(run(args))
    target = get_settings().voice_benchmark_path
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=target.parent, delete=False
    ) as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        temp = Path(handle.name)
    temp.replace(target)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
