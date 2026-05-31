import chromadb
import numpy as np
from pathlib import Path


class DocumentVectorStore:
    """
    ChromaDB wrapper with two-stage MaxSim retrieval.

    Stage 1 - ChromaDB (fast):
        Mean-pooled vectors stored in ChromaDB.
        Query returns top-k candidates quickly.

    Stage 2 - MaxSim rerank (accurate):
        Full patch tensors stored as .npy files on disk.
        For each candidate page, compute MaxSim score.
        Re-rank and return top-k.

    MaxSim formula (ColBERT-style late interaction):
        For each query token, find max cosine similarity with any page patch.
        Sum those max values across all query tokens.
        Higher = more relevant.
    """

    COLLECTION_NAME = "financial_docs"

    def __init__(self, persist_dir: str = "./chroma_db"):
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )
        print(f"[vector_store] ChromaDB at {persist_dir}")
        print(f"[vector_store] Collection '{self.COLLECTION_NAME}' has {self.collection.count()} pages indexed")

    # Add / exists / delete

    def add_page(
        self,
        mean_embedding: np.ndarray,
        page_info: dict,
        patch_matrix: np.ndarray = None,
        embeddings_dir: str = None
    ):
        """
        Store a page in ChromaDB and optionally save patch matrix to disk.

        Args:
            mean_embedding: (128,) mean-pooled vector
            page_info:      dict with doc_name, page_num, image_path, etc.
            patch_matrix:   (N, 128) full patch vectors - saved as .npy if provided
            embeddings_dir: directory to save .npy files
        """
        doc_id = f"{page_info['doc_name']}_page_{page_info['page_num']:04d}"

        # Save full patch matrix as .npy for MaxSim
        npy_path = ""
        if patch_matrix is not None and embeddings_dir is not None:
            Path(embeddings_dir).mkdir(parents=True, exist_ok=True)
            npy_path = str(Path(embeddings_dir) / f"{doc_id}.npy")
            np.save(npy_path, patch_matrix)

        self.collection.add(
            embeddings=[mean_embedding.tolist()],
            ids=[doc_id],
            metadatas=[{
                "doc_name":    page_info["doc_name"],
                "page_num":    int(page_info["page_num"]),
                "total_pages": int(page_info["total_pages"]),
                "image_path":  page_info["image_path"],
                "pdf_path":    page_info["pdf_path"],
                "npy_path":    npy_path
            }]
        )

    def page_exists(self, doc_name: str, page_num: int) -> bool:
        doc_id = f"{doc_name}_page_{page_num:04d}"
        result = self.collection.get(ids=[doc_id])
        return len(result["ids"]) > 0

    def npy_exists(self, doc_name: str, page_num: int) -> bool:
        """Check if the .npy patch file exists for this page."""
        doc_id = f"{doc_name}_page_{page_num:04d}"
        result = self.collection.get(ids=[doc_id], include=["metadatas"])
        if not result["ids"]:
            return False
        npy_path = result["metadatas"][0].get("npy_path", "")
        return bool(npy_path) and Path(npy_path).exists()

    def delete_document(self, doc_name: str):
        results = self.collection.get(where={"doc_name": doc_name})
        if results["ids"]:
            self.collection.delete(ids=results["ids"])
            print(f"[vector_store] Deleted {len(results['ids'])} pages for '{doc_name}'")

    # Query methods

    def query(self, query_embedding: np.ndarray, top_k: int = 5, doc_names: list = None) -> list:
        """
        Stage 1: fast mean-pool retrieval from ChromaDB.
        Optionally filters to specific documents before retrieval.
        """
        kwargs = dict(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k, self.collection.count()),
            include=["metadatas", "distances"]
        )
        if doc_names:
            kwargs["where"] = {"doc_name": {"$in": doc_names}}

        results = self.collection.query(**kwargs)

        pages = []
        for metadata, distance in zip(results["metadatas"][0], results["distances"][0]):
            pages.append({
                **metadata,
                "similarity_score": round(1 - distance, 4)
            })
        return pages

    def query_maxsim(
        self,
        query_mean: np.ndarray,
        query_tokens: np.ndarray,
        top_k: int = 3,
        candidates: int = 20,
        doc_names: list = None
    ) -> list:
        """
        Two-stage retrieval with optional document scope filtering.

        Args:
            query_mean:   (128,)   mean-pooled query vector (for Stage 1)
            query_tokens: (M, 128) all query token vectors  (for Stage 2)
            top_k:        final number of pages to return
            candidates:   how many Stage 1 candidates to rerank
            doc_names:    optional list of doc_names to restrict search to.
                          None = search all documents.

        Returns:
            List of page dicts sorted by MaxSim score (best first).
        """
        # Stage 1: fast candidate retrieval (with optional doc filter)
        candidate_pages = self.query(query_mean, top_k=candidates, doc_names=doc_names)

        if not candidate_pages:
            return []

        # Stage 2: MaxSim rerank
        scored = []
        for page in candidate_pages:
            npy_path = page.get("npy_path", "")

            if npy_path and Path(npy_path).exists():
                patch_matrix = np.load(npy_path)           # (N, 128)
                score = self._maxsim(query_tokens, patch_matrix)
            else:
                # Fallback: use cosine similarity if .npy missing
                score = page["similarity_score"]

            scored.append((score, page))

        # Sort by MaxSim score descending
        scored.sort(key=lambda x: x[0], reverse=True)

        results = []
        for score, page in scored[:top_k]:
            results.append({
                **page,
                "maxsim_score": round(float(score), 4)
            })
        return results

    @staticmethod
    def _maxsim(query_vectors: np.ndarray, doc_vectors: np.ndarray) -> float:
        """
        MaxSim late interaction score (ColBERT-style).

        For each query token, find max cosine similarity with any doc patch.
        Sum those max values across all query tokens.

        Args:
            query_vectors: (M, 128) query token embeddings
            doc_vectors:   (N, 128) document patch embeddings

        Returns:
            Scalar float score (higher = more relevant)
        """
        # L2 normalize both matrices (cosine sim = dot product of unit vectors)
        q = query_vectors / (np.linalg.norm(query_vectors, axis=1, keepdims=True) + 1e-8)
        d = doc_vectors   / (np.linalg.norm(doc_vectors,   axis=1, keepdims=True) + 1e-8)

        # (M, N) similarity matrix
        sim_matrix = q @ d.T

        # Max over doc patches for each query token, then sum
        return float(sim_matrix.max(axis=1).sum())

    def get_stats(self) -> dict:
        return {"total_pages_indexed": self.collection.count()}