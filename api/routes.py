import time
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile

from api.models import (
    Citation,
    DeleteResponse,
    DocumentInfo,
    DocumentsResponse,
    HealthResponse,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from ingestion.pdf_renderer import render_pdf_pages
from query.graph import build_graph
from query.nodes import get_embedder, get_store

router = APIRouter()

PDF_DIR        = Path("data/pdfs")
PAGES_DIR      = Path("data/pages")
EMBEDDINGS_DIR = "data/embeddings"

# Graph singleton - compiled once, reused across requests
_graph = None

def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


# ── POST /query ───────────────────────────────────────────────────────────────

@router.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    """
    Ask a natural language question against all indexed documents.
    Runs the full LangGraph pipeline: retrieve -> classify -> agent -> synthesize.
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    start = time.time()

    initial_state = {
        "query":           request.question,
        "retrieved_pages": [],
        "query_type":      "",
        "agent_outputs":   {},
        "final_answer":    "",
        "citations":       []
    }

    result = get_graph().invoke(initial_state)

    elapsed = round(time.time() - start, 2)

    citations = [
        Citation(
            doc_name=c["doc_name"],
            page_num=c["page_num"],
            score=c["score"],
            image_path=c["image_path"]
        )
        for c in result.get("citations", [])
    ]

    return QueryResponse(
        answer=result.get("final_answer", ""),
        query_type=result.get("query_type", ""),
        citations=citations,
        processing_time_seconds=elapsed
    )


# ── POST /ingest ──────────────────────────────────────────────────────────────

@router.post("/ingest", response_model=IngestResponse)
async def ingest(file: UploadFile = File(...)):
    """
    Upload a PDF and index it into ChromaDB.
    Saves page images to data/pages/ and patch vectors to data/embeddings/.
    """
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    # Save uploaded file to disk
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = PDF_DIR / file.filename
    content = await file.read()
    with open(pdf_path, "wb") as f:
        f.write(content)

    embedder = get_embedder()
    store    = get_store()

    # Render pages
    pages = render_pdf_pages(str(pdf_path), output_dir=str(PAGES_DIR))

    new_pages = 0
    for page_info in pages:
        doc_name = page_info["doc_name"]
        page_num = page_info["page_num"]

        # Skip if already fully indexed
        if store.page_exists(doc_name, page_num) and store.npy_exists(doc_name, page_num):
            continue

        # Remove stale ChromaDB entry if .npy is missing
        if store.page_exists(doc_name, page_num):
            store.collection.delete(ids=[f"{doc_name}_page_{page_num:04d}"])

        mean_vec, patch_matrix = embedder.embed_page_full(page_info["image_path"])
        store.add_page(mean_vec, page_info, patch_matrix, EMBEDDINGS_DIR)
        new_pages += 1

    return IngestResponse(
        message=f"Indexed {new_pages} new pages from '{file.filename}'",
        doc_name=pdf_path.stem,
        pages_indexed=new_pages
    )


# ── GET /documents ────────────────────────────────────────────────────────────

@router.get("/documents", response_model=DocumentsResponse)
def list_documents():
    """List all indexed documents with their page counts."""
    store   = get_store()
    results = store.collection.get(include=["metadatas"])

    # Aggregate page counts per document
    doc_pages: dict[str, int] = {}
    for meta in results["metadatas"]:
        name = meta["doc_name"]
        doc_pages[name] = doc_pages.get(name, 0) + 1

    documents = [
        DocumentInfo(doc_name=name, page_count=count)
        for name, count in sorted(doc_pages.items())
    ]

    return DocumentsResponse(
        documents=documents,
        total_pages=sum(d.page_count for d in documents)
    )


# ── DELETE /documents/{doc_name} ──────────────────────────────────────────────

@router.delete("/documents/{doc_name}", response_model=DeleteResponse)
def delete_document(doc_name: str):
    """Remove all pages of a document from the index."""
    store = get_store()
    store.delete_document(doc_name)
    return DeleteResponse(message=f"Deleted '{doc_name}' from index.")


# ── GET /health ───────────────────────────────────────────────────────────────

@router.get("/health", response_model=HealthResponse)
def health():
    """Quick liveness check - also returns total pages indexed."""
    store = get_store()
    return HealthResponse(
        status="ok",
        pages_indexed=store.get_stats()["total_pages_indexed"]
    )
