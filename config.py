"""Central configuration for AI Company OS."""

from pathlib import Path

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536
    openai_max_retries: int = 3

    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_collection: str = "ai_company_memory"

    workspace_dir: Path = Path("workspace")
    outputs_dir: Path = Path("outputs")
    max_tool_iterations: int = 5
    rag_top_k: int = 5
    embedding_cache_size: int = 256

    prefect_schedule_cron: str = "0 9 * * *"
    daily_parallel_workers: int = 2
    daily_tasks: list[str] = [
        "分析今日AI行业新闻并输出报告",
        "总结中国最新AI政策并给创业建议",
        "生成A股科技板块投资机会",
    ]

    api_key: str = ""  # optional API auth token


settings = Settings()
settings.workspace_dir.mkdir(parents=True, exist_ok=True)
settings.outputs_dir.mkdir(parents=True, exist_ok=True)


def validate_runtime() -> list[str]:
    """Return list of configuration warnings (non-fatal)."""
    warnings: list[str] = []
    if not settings.openai_api_key:
        warnings.append("OPENAI_API_KEY not set — LLM and embedding calls will fail")
    return warnings
