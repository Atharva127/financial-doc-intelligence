"""
main.py - FastAPI application entry point

Startup loads ColQwen2 + ChromaDB once so the first query is instant.

Run:
    uvicorn main:app --reload --port 8000

Interactive docs:
    http://localhost:8000/docs
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import router
from query.nodes import get_embedder, get_store


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load heavy resources once at startup, not per-request."""
    print("Loading ColQwen2 encoder...")
    get_embedder()
    print("Connecting to ChromaDB...")
    get_store()
    print("API ready.")
    yield
    # Nothing to clean up for now


app = FastAPI(
    title="Financial Document Intelligence API",
    description="Multi-agent document QA using ColQwen2 + LangGraph + GPT-4o",
    version="1.0.0",
    lifespan=lifespan
)

# Allow the D3.js frontend (any origin in dev, tighten in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
