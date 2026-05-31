from pydantic import BaseModel


# ── /query ────────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str

class Citation(BaseModel):
    doc_name:   str
    page_num:   int
    score:      float
    image_path: str

class QueryResponse(BaseModel):
    answer:                   str
    query_type:               str
    citations:                list[Citation]
    processing_time_seconds:  float


# ── /ingest ───────────────────────────────────────────────────────────────────

class IngestResponse(BaseModel):
    message:       str
    doc_name:      str
    pages_indexed: int


# ── /documents ────────────────────────────────────────────────────────────────

class DocumentInfo(BaseModel):
    doc_name:   str
    page_count: int

class DocumentsResponse(BaseModel):
    documents:   list[DocumentInfo]
    total_pages: int


# ── /documents/{doc_name} DELETE ──────────────────────────────────────────────

class DeleteResponse(BaseModel):
    message: str


# ── /health ───────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status:        str
    pages_indexed: int
