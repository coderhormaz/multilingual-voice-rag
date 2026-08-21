"""Generate a deterministic 100-query Sarvam Bulbul v3 voice benchmark corpus."""

from __future__ import annotations

import base64
import json

import httpx

from app.config import get_settings
from app.msmarco import stream_msmarco

LANGUAGES = {
    "hi": "hi-IN",
    "bn": "bn-IN",
    "ta": "ta-IN",
    "te": "te-IN",
    "gu": "gu-IN",
    "kn": "kn-IN",
    "ml": "ml-IN",
    "mr": "mr-IN",
    "pa": "pa-IN",
    "or": "od-IN",
}
SPEAKERS = ("shubh", "priya")


def main() -> None:
    settings = get_settings()
    if not settings.sarvam_api_key:
        raise RuntimeError("SARVAM_API_KEY is required to generate voice fixtures")
    output = settings.root_dir / "benchmarks" / "voice-fixtures"
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    with httpx.Client(timeout=60) as client:
        for language, bcp47 in LANGUAGES.items():
            dataset = stream_msmarco(language, "validation")
            for index, example in enumerate(dataset):
                if index >= 10:
                    break
                text = " ".join(str(example["query"]).split())
                speaker = SPEAKERS[index % len(SPEAKERS)]
                response = client.post(
                    "https://api.sarvam.ai/text-to-speech",
                    headers={"api-subscription-key": settings.sarvam_api_key},
                    json={
                        "text": text,
                        "language_code": bcp47,
                        "speaker": speaker,
                        "pace": 1.0,
                        "speech_sample_rate": 16000,
                        "model": "bulbul:v3",
                        "output_audio_codec": "wav",
                        "temperature": 0.3,
                    },
                )
                response.raise_for_status()
                audio = base64.b64decode(response.json()["audios"][0])
                name = f"{language}-{index:02d}.wav"
                (output / name).write_bytes(audio)
                rows.append(
                    {
                        "file": name,
                        "language": language,
                        "bcp47": bcp47,
                        "query_id": int(example["query_id"]),
                        "expected_transcript": text,
                        "speaker": speaker,
                        "tts_model": "bulbul:v3",
                        "sample_rate": 16000,
                    }
                )
                print(f"generated {len(rows)}/100: {name}", flush=True)
    manifest = {
        "generator": "Sarvam Bulbul v3",
        "sample_count": len(rows),
        "languages": list(LANGUAGES),
        "fixtures": rows,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
