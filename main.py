"""
main.py - FastAPI application entry point

Run:
    uvicorn main:app --reload --port 8000
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import router
from query.nodes import get_embedder, get_store
from utils.logging_config import setup_logging, get_logger

setup_logging()
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Financial Document Intelligence API")
    logger.info("Loading ColQwen2 encoder...")
    get_embedder()
    logger.info("Connecting to ChromaDB...")
    get_store()
    logger.info("API ready")
    yield
    logger.info("Shutting down")


app = FastAPI(
    title="Financial Document Intelligence API",
    description="Multi-agent document QA using ColQwen2 + LangGraph + GPT-4o",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)