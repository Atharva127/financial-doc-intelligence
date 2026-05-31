"""
recover_index.py - Rebuild ChromaDB from existing .npy files on disk.

Use this when ChromaDB loses entries but the .npy patch files
and page images still exist locally.
No model loading. No re-embedding. Runs in seconds.

Usage:
    python recover_index.py
"""

import numpy as np
from pathlib import Path
from ingestion.vector_store import DocumentVectorStore

EMBEDDINGS_DIR = Path("data/embeddings")
PAGES_DIR      = Path("data/pages")
CHROMA_DIR     = "./chroma_db"


def main():
    store = DocumentVectorStore(persist_dir=CHROMA_DIR)

    npy_files = sorted(EMBEDDINGS_DIR.glob("*.npy"))
    print(f"Found {len(npy_files)} .npy files on disk")
    print(f"ChromaDB currently has {store.get_stats()['total_pages_indexed']} pages\n")

    added   = 0
    skipped = 0
    errors  = []

    for npy_path in npy_files:
        # Parse doc_name and page_num from filename
        # Expected format: {doc_name}_page_{NNNN}.npy
        stem  = npy_path.stem   # e.g. "alphabet_10k_2025_page_0042"
        parts = stem.rsplit("_page_", 1)

        if len(parts) != 2:
            errors.append(f"Unrecognized filename: {npy_path.name}")
            continue

        doc_name = parts[0]
        try:
            page_num = int(parts[1])
        except ValueError:
            errors.append(f"Bad page number in: {npy_path.name}")
            continue

        # Skip pages already in ChromaDB
        if store.page_exists(doc_name, page_num):
            skipped += 1
            continue

        # Load patch matrix from disk
        patches  = np.load(str(npy_path))   # (N, 128)
        mean_vec = patches.mean(axis=0)     # (128,)

        # Count total pages for this document
        total_pages = len(list(EMBEDDINGS_DIR.glob(f"{doc_name}_page_*.npy")))

        image_path = str(PAGES_DIR / f"{doc_name}_page_{page_num:04d}.png")

        page_info = {
            "doc_name":    doc_name,
            "page_num":    page_num,
            "total_pages": total_pages,
            "image_path":  image_path,
            "pdf_path":    f"data/pdfs/{doc_name}.pdf"
        }

        store.add_page(
            mean_embedding=mean_vec,
            page_info=page_info,
            patch_matrix=patches,
            embeddings_dir=str(EMBEDDINGS_DIR)
        )
        added += 1

        if added % 20 == 0:
            print(f"  Progress: {added} pages added...")

    print(f"\nDone.")
    print(f"  Added:   {added}")
    print(f"  Skipped: {skipped} (already in index)")
    if errors:
        print(f"  Errors:  {len(errors)}")
        for e in errors:
            print(f"    {e}")

    print(f"\nTotal pages in index: {store.get_stats()['total_pages_indexed']}")


if __name__ == "__main__":
    main()
