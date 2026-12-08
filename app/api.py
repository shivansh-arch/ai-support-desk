"""HTTP layer: wires settings, retrieval, DocsBot and the Triage Agent into a FastAPI app."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import Settings, build_model, load_settings
from app.docsbot import DocsBot
from app.guards import BudgetedModel, LRUCache, RateLimiter
from app.ingest import load_docs
from app.orders import OrderStore
from app.retrieval import HybridRetriever, build_embedder
from app.triage import Ticket, TriageAgent

STATIC_DIR = Path(__file__).parent / "static"
_FROM_SETTINGS = object()


class Turn(BaseModel):
    role: str = Field(max_length=20)
    content: str = Field(max_length=2000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    history: list[Turn] = Field(default_factory=list, max_length=20)


def client_ip(request: Request) -> str:
    # Behind a proxy (Hugging Face, Render) the real client is the first X-Forwarded-For entry.
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def create_app(settings: Settings | None = None, *, model=_FROM_SETTINGS, embedder=_FROM_SETTINGS) -> FastAPI:
    settings = settings or load_settings()
    if model is _FROM_SETTINGS:
        model = build_model(settings)
    if embedder is _FROM_SETTINGS:
        embedder = build_embedder(settings.use_dense, settings.embed_model)
    if model is not None and settings.llm_daily_call_limit > 0:
        model = BudgetedModel(model, settings.llm_daily_call_limit)

    chunks = load_docs(settings.docs_dir)
    retriever = HybridRetriever(chunks, embedder)
    orders = OrderStore.from_json(settings.orders_path)
    tickets = json.loads(Path(settings.tickets_path).read_text(encoding="utf-8"))
    bot = DocsBot(retriever, model, company=settings.company, support_email=settings.support_email,
                  top_k=settings.top_k, min_bm25=settings.min_bm25, min_dense=settings.min_dense)
    agent = TriageAgent(model, retriever, orders, company=settings.company,
                        refund_review_limit=settings.refund_review_limit)
    limiter = RateLimiter(settings.rate_limit_per_minute, window_seconds=60)
    answer_cache, triage_cache = LRUCache(256), LRUCache(256)

    app = FastAPI(title=f"{settings.company} AI Support Desk", docs_url="/api/docs", redoc_url=None)
    app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins),
                       allow_methods=["GET", "POST"], allow_headers=["Content-Type"])

    def enforce_rate_limit(request: Request) -> None:
        if not limiter.allow(client_ip(request)):
            raise HTTPException(status_code=429, detail="Too many requests. Please wait a minute.")

    @app.get("/api/health")
    def health() -> dict:
        return {"ok": True, "company": settings.company, "llm": model is not None,
                "dense_retrieval": retriever.uses_dense, "chunks": len(chunks)}

    @app.post("/api/chat")
    def chat(body: ChatRequest, request: Request) -> dict:
        enforce_rate_limit(request)
        # Only first questions are cached: a follow-up depends on the conversation before it.
        key = " ".join(body.question.lower().split()) if not body.history else None
        if key and (cached := answer_cache.get(key)) is not None:
            return cached
        answer = bot.ask(body.question, [turn.model_dump() for turn in body.history]).to_dict()
        if key and answer["mode"] == "llm":  # never cache a fallback: retry the LLM next time
            answer_cache.put(key, answer)
        return answer

    @app.get("/api/tickets")
    def list_tickets() -> list[dict]:
        return tickets

    @app.post("/api/triage")
    def triage(ticket: Ticket, request: Request) -> dict:
        enforce_rate_limit(request)
        key = json.dumps(ticket.model_dump(), sort_keys=True)
        if (cached := triage_cache.get(key)) is not None:
            return cached
        result = agent.triage(ticket).to_dict()
        if result["mode"] == "agent":
            triage_cache.put(key, result)
        return result

    @app.get("/", include_in_schema=False)
    def home() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/triage", include_in_schema=False)
    def triage_page() -> FileResponse:
        return FileResponse(STATIC_DIR / "triage.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app
