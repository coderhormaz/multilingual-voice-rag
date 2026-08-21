from __future__ import annotations

import asyncio
import json
import logging
from urllib.parse import urlencode

import websockets
from fastapi import WebSocket, WebSocketDisconnect

from .config import Settings

logger = logging.getLogger(__name__)


def sarvam_url(settings: Settings, language_code: str) -> str:
    parameters = {
        "language-code": language_code,
        "model": settings.sarvam_model,
        "mode": settings.sarvam_mode,
        "sample_rate": "16000",
        "input_audio_codec": "pcm_s16le",
        "high_vad_sensitivity": "true",
        "vad_signals": "true",
        "flush_signal": "true",
    }
    return f"{settings.sarvam_ws_url}?{urlencode(parameters)}"


def normalize_sarvam_message(raw: str) -> dict:
    message = json.loads(raw)
    data = message.get("data", {})
    message_type = message.get("type", "")
    transcript = data.get("transcript") or message.get("transcript")
    if transcript:
        return {
            "type": "transcript",
            "transcript": transcript,
            "request_id": data.get("request_id") or message.get("request_id"),
            "metrics": data.get("metrics", {}),
            "final": message_type in {"data", "transcript"},
        }
    if message_type in {"events", "speech_start", "speech_end"}:
        signal = str(data.get("signal_type") or message_type).casefold()
        event = (
            "start"
            if signal in {"start_speech", "speech_start", "start"}
            else "end"
            if signal in {"end_speech", "speech_end", "end"}
            else signal
        )
        return {
            "type": "speech_event",
            "event": event,
        }
    return message


async def stream_sarvam(websocket: WebSocket, settings: Settings) -> None:
    await websocket.accept()
    if not settings.sarvam_api_key:
        await websocket.send_json(
            {
                "type": "error",
                "code": "missing_sarvam_key",
                "message": "Voice transcription is not configured. You can still type a query.",
            }
        )
        await websocket.close(code=1011)
        return

    language_code = websocket.query_params.get("language", "unknown")
    remote_url = sarvam_url(settings, language_code)
    try:
        async with websockets.connect(
            remote_url,
            additional_headers={"Api-Subscription-Key": settings.sarvam_api_key},
            open_timeout=5,
            close_timeout=2,
            max_size=2**22,
        ) as sarvam:

            async def client_to_sarvam() -> None:
                while True:
                    message = await websocket.receive_json()
                    if message.get("type") == "audio":
                        await sarvam.send(
                            json.dumps(
                                {
                                    "audio": {
                                        "data": message["data"],
                                        "encoding": "audio/wav",
                                        "sample_rate": "16000",
                                    }
                                }
                            )
                        )
                    elif message.get("type") == "flush":
                        await sarvam.send(json.dumps({"type": "flush"}))
                    elif message.get("type") == "cancel":
                        await sarvam.close(code=1000)
                        return

            async def sarvam_to_client() -> None:
                async for raw in sarvam:
                    await websocket.send_json(normalize_sarvam_message(raw))

            tasks = [
                asyncio.create_task(client_to_sarvam()),
                asyncio.create_task(sarvam_to_client()),
            ]
            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in pending:
                task.cancel()
            await asyncio.gather(*done, return_exceptions=True)
    except WebSocketDisconnect:
        return
    except Exception as exc:  # noqa: BLE001 - provider boundary must close safely
        try:
            await websocket.send_json(
                {
                    "type": "error",
                    "code": "stt_unavailable",
                    "message": "Live transcription disconnected. Your transcript is still editable.",
                    "detail": type(exc).__name__,
                }
            )
        except Exception:
            logger.debug("Unable to deliver STT error because the client disconnected", exc_info=True)
