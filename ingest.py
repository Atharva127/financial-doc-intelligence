"""
ingest.py - Run the full ingestion pipeline

Usage:
    python ingest.py                              # all PDFs in data/pdfs/
    python ingest.py --pdf data/pdfs/file.pdf     # specific PDF
    python ingest.py --reingest                   # force re-embed all pages
"""

import argparse
from pathlib import Path
from tqdm import tqdm

from ingestion.pdf_renderer import render_pdf_pages
from ingestion.embedder import PageEmbedder
from ingestion.vector_store import DocumentVectorStore

PDF_DIR        = Path("data/pdfs")
PAGES_DIR      = Path("data/pages")
EMBEDDINGS_DIR = "data/embeddings"
CHROMA_DIR     = "./chroma_db"
MODEL_NAME     = "vidore/colqwen2-v1.0"


def ingest_document(
    pdf_path: str,
    embedder: PageEmbedder,
    store: DocumentVectorStore,
    reingest: bool = False
):
    print(f"\n{'='*60}")
    print(f"Ingesting: {pdf_path}")
    print(f"{'='*60}")

    pages = render_pdf_pages(pdf_path, output_dir=PAGES_DIR)

    new_pages = 0
    skipped   = 0

    for page_info in tqdm(pages, desc="Embedding + storing pages"):
        doc_name = page_info["doc_name"]
        page_num = page_info["page_num"]

        # Skip if already fully indexed (ChromaDB + .npy) unless reingest flag set
        if not reingest and store.page_exists(doc_name, page_num) and store.npy_exists(doc_name, page_num):
            skipped += 1
            continue

        # If page exists in ChromaDB but .npy is missing, delete and re-add
        if store.page_exists(doc_name, page_num):
            store.collection.delete(ids=[f"{doc_name}_page_{page_num:04d}"])

        # embed_page_full returns BOTH mean vector and full patch matrix
        mean_vec, patch_matrix = embedder.embed_page_full(page_info["image_path"])

        store.add_page(
            mean_embedding=mean_vec,
            page_info=page_info,
            patch_matrix=patch_matrix,
            embeddings_dir=EMBEDDINGS_DIR
        )
        new_pages += 1

    print(f"\nResult: {new_pages} new pages indexed, {skipped} skipped")
    print(f"Total pages in store: {store.get_stats()['total_pages_indexed']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf",      type=str,  default=None)
    parser.add_argument("--reingest", action="store_true", help="Force re-embed all pages")
    args = parser.parse_args()

    embedder = PageEmbedder(model_name=MODEL_NAME)
    store    = DocumentVectorStore(persist_dir=CHROMA_DIR)

    if args.pdf:
        pdf_files = [Path(args.pdf)]
    else:
        pdf_files = list(PDF_DIR.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDFs found in {PDF_DIR}/")
        return

    print(f"Found {len(pdf_files)} PDF(s)")

    for pdf_path in pdf_files:
        ingest_document(str(pdf_path), embedder, store, reingest=args.reingest)

    print("\nIngestion complete.")


if __name__ == "__main__":
    main()
