"""
rename_doc.py - Rename a document in the index without re-embedding.

Fetches existing embeddings from ChromaDB, renames disk files,
deletes old entries, re-inserts with corrected names.
No model loading needed.

Usage:
    python rename_doc.py
"""

from pathlib import Path
from ingestion.vector_store import DocumentVectorStore

OLD_NAME = '8873e505-7403-4c46-b377-81d814482cbb (1)'
NEW_NAME = 'alphabet_10k_2025'


def main():
    store = DocumentVectorStore(persist_dir='./chroma_db')

    # Fetch all pages for old doc, INCLUDING their stored embeddings
    results = store.collection.get(
        where={"doc_name": OLD_NAME},
        include=["metadatas", "embeddings"]
    )

    n = len(results['ids'])
    if n == 0:
        print(f"No pages found for '{OLD_NAME}'. Already renamed?")
        return

    print(f"Found {n} pages for '{OLD_NAME}' - renaming to '{NEW_NAME}'")

    new_ids        = []
    new_embeddings = []
    new_metadatas  = []
    rename_errors  = []

    for doc_id, metadata, embedding in zip(
        results['ids'], results['metadatas'], results['embeddings']
    ):
        page_num = metadata['page_num']

        # Build new paths using Windows-compatible separators
        new_image_path = str(Path('data') / 'pages'      / f'{NEW_NAME}_page_{page_num:04d}.png')
        new_npy_path   = str(Path('data') / 'embeddings' / f'{NEW_NAME}_page_{page_num:04d}.npy')
        new_id         = f'{NEW_NAME}_page_{page_num:04d}'

        # Rename files on disk (handle both / and \ from Colab paths)
        for old_path_str, new_path_str in [
            (metadata.get('image_path', ''), new_image_path),
            (metadata.get('npy_path',   ''), new_npy_path)
        ]:
            old_path = Path(old_path_str)
            new_path = Path(new_path_str)
            if old_path.exists():
                new_path.parent.mkdir(parents=True, exist_ok=True)
                old_path.replace(new_path)
            else:
                rename_errors.append(f"Not found: {old_path}")

        new_ids.append(new_id)
        new_embeddings.append(embedding)
        new_metadatas.append({
            **metadata,
            'doc_name':   NEW_NAME,
            'image_path': new_image_path,
            'npy_path':   new_npy_path
        })

    if rename_errors:
        print(f"\nWarning: {len(rename_errors)} files not found on disk:")
        for e in rename_errors[:5]:
            print(f"  {e}")

    # Delete old ChromaDB entries
    store.collection.delete(ids=results['ids'])
    print(f"Deleted {n} old entries from ChromaDB")

    # Re-insert with corrected IDs, same embeddings, updated metadata
    store.collection.add(
        ids=new_ids,
        embeddings=new_embeddings,
        metadatas=new_metadatas
    )
    print(f"Re-inserted {n} entries as '{NEW_NAME}'")
    print(f"\nTotal pages in index: {store.get_stats()['total_pages_indexed']}")
    print("Done. No re-embedding was needed.")


if __name__ == '__main__':
    main()
