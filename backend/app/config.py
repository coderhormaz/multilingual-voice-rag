from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_CONFIG_PATH = Path(__file__).resolve()
_PROJECT_ROOT = (
    _CONFIG_PATH.parents[2]
    if _CONFIG_PATH.parents[1].name == "backend"
    else _CONFIG_PATH.parents[1]
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=("../.env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "development"
    frontend_origin: str = "http://localhost:3000,http://127.0.0.1:3000"

    sarvam_api_key: str = ""
    sarvam_ws_url: str = "wss://api.sarvam.ai/speech-to-text/ws"
    sarvam_model: str = "saaras:v4"
    sarvam_mode: str = "codemix"

    qdrant_url: str = ""
    qdrant_path: Path = Path("backend/data/qdrant")
    qdrant_api_key: str = ""
    qdrant_collection: str = "signal-msmarco-xi"
    qdrant_prefer_grpc: bool = False
    qdrant_point_cap: int = Field(default=600_000, ge=1_000, le=10_000_000)
    embedding_model: str = "intfloat/multilingual-e5-small"
    embedding_onnx_file: str = "onnx/model_O4.onnx"
    sparse_db_path: Path = Path("backend/data/sparse.db")

    generation_base_url: str = ""
    generation_api_key: str = ""
    generation_model: str = ""

    dense_score_threshold: float = Field(default=0.72, ge=0, le=1)
    low_evidence_threshold: float = Field(default=0.42, ge=0, le=1)
    request_timeout_ms: int = Field(default=8000, ge=250, le=60_000)
    rate_limit_per_minute: int = Field(default=30, ge=1, le=10_000)

    root_dir: Path = _PROJECT_ROOT

    @property
    def benchmark_path(self) -> Path:
        return self.root_dir / "benchmarks" / "latest.json"

    @property
    def voice_benchmark_path(self) -> Path:
        return self.root_dir / "benchmarks" / "voice-latest.json"

    @property
    def resolved_sparse_db_path(self) -> Path:
        return self.sparse_db_path if self.sparse_db_path.is_absolute() else self.root_dir / self.sparse_db_path

    @property
    def resolved_qdrant_path(self) -> Path:
        return self.qdrant_path if self.qdrant_path.is_absolute() else self.root_dir / self.qdrant_path

    @property
    def frontend_origins(self) -> list[str]:
        return [origin.strip() for origin in self.frontend_origin.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
