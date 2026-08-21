from urllib.parse import parse_qs, urlparse

from app.config import Settings
from app.stt import normalize_sarvam_message, sarvam_url


def test_sarvam_url_uses_streaming_contract() -> None:
    settings = Settings(
        sarvam_ws_url="wss://api.sarvam.ai/speech-to-text/ws",
        sarvam_model="saaras:v4",
        sarvam_mode="codemix",
    )

    parsed = urlparse(sarvam_url(settings, "hi-IN"))
    query = parse_qs(parsed.query)

    assert parsed.scheme == "wss"
    # Sarvam's Python SDK field is language_code, while the raw WebSocket
    # query parameter documented by the API reference is language-code.
    assert query["language-code"] == ["hi-IN"]
    assert "language_code" not in query
    assert query["model"] == ["saaras:v4"]
    assert query["mode"] == ["codemix"]
    assert query["sample_rate"] == ["16000"]
    assert query["input_audio_codec"] == ["pcm_s16le"]
    assert query["flush_signal"] == ["true"]


def test_normalize_sarvam_transcript_and_vad_event() -> None:
    transcript = normalize_sarvam_message(
        '{"type":"data","data":{"transcript":"नमस्ते","request_id":"req-1"}}'
    )
    event = normalize_sarvam_message(
        '{"type":"events","data":{"signal_type":"speech_start"}}'
    )

    assert transcript == {
        "type": "transcript",
        "transcript": "नमस्ते",
        "request_id": "req-1",
        "metrics": {},
        "final": True,
    }
    assert event == {"type": "speech_event", "event": "start"}


def test_normalize_sarvam_uppercase_end_event() -> None:
    event = normalize_sarvam_message(
        '{"type":"events","data":{"signal_type":"END_SPEECH"}}'
    )
    assert event == {"type": "speech_event", "event": "end"}
