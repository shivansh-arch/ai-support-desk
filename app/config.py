"""All configuration comes from environment variables (or a .env file locally).
To reuse this project for a client, you change env vars and the files in data/, not code."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    company: str = "Quillbrook"
    support_email: str = "support@quillbrook.example"
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_api_key: str = ""
    llm_model: str = ""
    llm_temperature: float | None = 0.2
    llm_daily_call_limit: int = 300
    use_dense: bool = True
    embed_model: str = "BAAI/bge-small-en-v1.5"
    min_bm25: float = 1.0
    min_dense: float = 0.6
    top_k: int = 4
    refund_review_limit: float = 100.0
    rate_limit_per_minute: int = 30
    cors_origins: tuple[str, ...] = ("*",)
    docs_dir: Path = ROOT / "data" / "docs"
    orders_path: Path = ROOT / "data" / "orders.json"
    tickets_path: Path = ROOT / "data" / "tickets.json"


def _text(name: str, default: str) -> str:
    return (os.environ.get(name) or "").strip() or default


def _number(name: str, default, cast=float):
    raw = (os.environ.get(name) or "").strip()
    return cast(raw) if raw else default


def _flag(name: str, default: bool) -> bool:
    raw = (os.environ.get(name) or "").strip().lower()
    return default if not raw else raw in ("1", "true", "yes", "on")


def load_settings() -> Settings:
    d = Settings()
    temperature = _text("LLM_TEMPERATURE", "0.2").lower()
    return Settings(
        company=_text("COMPANY_NAME", d.company),
        support_email=_text("SUPPORT_EMAIL", d.support_email),
        llm_base_url=_text("LLM_BASE_URL", d.llm_base_url),
        llm_api_key=_text("LLM_API_KEY", ""),
        llm_model=_text("LLM_MODEL", ""),
        llm_temperature=None if temperature in ("none", "off") else float(temperature),
        llm_daily_call_limit=_number("LLM_DAILY_CALL_LIMIT", d.llm_daily_call_limit, int),
        use_dense=_flag("USE_DENSE", d.use_dense),
        embed_model=_text("EMBED_MODEL", d.embed_model),
        min_bm25=_number("MIN_BM25_SCORE", d.min_bm25),
        min_dense=_number("MIN_DENSE_SCORE", d.min_dense),
        top_k=_number("TOP_K", d.top_k, int),
        refund_review_limit=_number("REFUND_REVIEW_LIMIT", d.refund_review_limit),
        rate_limit_per_minute=_number("RATE_LIMIT_PER_MINUTE", d.rate_limit_per_minute, int),
        cors_origins=tuple(o.strip() for o in _text("CORS_ORIGINS", "*").split(",") if o.strip()),
        docs_dir=Path(_text("DOCS_DIR", str(d.docs_dir))),
        orders_path=Path(_text("ORDERS_PATH", str(d.orders_path))),
        tickets_path=Path(_text("TICKETS_PATH", str(d.tickets_path))),
    )


def build_model(settings: Settings):
    if not (settings.llm_api_key and settings.llm_model):
        log.info("LLM_API_KEY or LLM_MODEL not set: running in offline mode (no LLM calls).")
        return None
    from app.llm import OpenAICompatibleModel

    return OpenAICompatibleModel(base_url=settings.llm_base_url, api_key=settings.llm_api_key,
                                 model=settings.llm_model, temperature=settings.llm_temperature)
