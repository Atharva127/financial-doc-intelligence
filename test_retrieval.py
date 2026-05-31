"""
test_retrieval.py - Quick smoke test after ingestion

Loads the ColQwen2 query encoder, embeds a test question,
and retrieves the top matching pages from ChromaDB.
Run this after ingest.py to confirm the pipeline is working.

Usage:
    python test_retrieval.py
"""

from ingestion.embedder import PageEmbedder
from ingestion.vector_store import DocumentVectorStore

CHROMA_DIR = "./chroma_db"
MODEL_NAME = "vidore/colqwen2-v1.0"

TEST_QUERIES = [
    "What was the total revenue?",
    "What are the operating expenses?",
    "Show me the balance sheet",
]


def main():
    embedder = PageEmbedder(model_name=MODEL_NAME)
    store    = DocumentVectorStore(persist_dir=CHROMA_DIR)

    stats = store.get_stats()
    print(f"\nIndex contains {stats['total_pages_indexed']} pages\n")

    if stats["total_pages_indexed"] == 0:
        print("Index is empty. Run ingest.py first.")
        return

    for query in TEST_QUERIES:
        print(f"Query: '{query}'")
        print("-" * 50)

        query_vector = embedder.embed_query(query)
        results = store.query(query_vector, top_k=3)

        for i, page in enumerate(results, 1):
            print(f"  {i}. [{page['doc_name']}] Page {page['page_num']}/{page['total_pages']} "
                  f"  score={page['similarity_score']}")
            print(f"     Image: {page['image_path']}")
        print()


if __name__ == "__main__":
    main()
