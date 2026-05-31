import torch
import numpy as np
from PIL import Image
from colpali_engine.models import ColQwen2, ColQwen2Processor


class PageEmbedder:
    """
    Wraps ColQwen2 for embedding page images and text queries.

    Two modes:
      embed_page()       -> (128,) mean-pooled vector  [legacy, still used for ChromaDB]
      embed_page_full()  -> (128,) mean + (N, 128) all patches  [MaxSim upgrade]

      embed_query()      -> (128,) mean-pooled vector  [legacy]
      embed_query_full() -> (128,) mean + (M, 128) all tokens   [MaxSim upgrade]
    """

    EMBEDDING_DIM = 128

    def __init__(self, model_name: str = "vidore/colqwen2-v1.0"):
        print(f"[embedder] Loading ColQwen2 from {model_name} ...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[embedder] Device: {self.device}")

        self.model = ColQwen2.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map={"": "cpu"}
        ).eval()

        self.processor = ColQwen2Processor.from_pretrained(model_name)
        print(f"[embedder] ColQwen2 ready.")

    # Page embedding

    def embed_page(self, image_path: str) -> np.ndarray:
        """Legacy: returns mean-pooled (128,) vector."""
        mean_vec, _ = self.embed_page_full(image_path)
        return mean_vec

    def embed_page_full(self, image_path: str) -> tuple:
        """
        Returns:
            mean_vector:   (128,)   for ChromaDB storage
            patch_matrix:  (N, 128) for MaxSim scoring - saved as .npy
        """
        image = Image.open(image_path).convert("RGB")
        batch = self.processor.process_images([image]).to(self.model.device)

        with torch.no_grad():
            embeddings = self.model(**batch)  # (1, N, 128)

        patch_matrix = embeddings[0].cpu().float().numpy()  # (N, 128)
        mean_vector  = patch_matrix.mean(axis=0)            # (128,)
        return mean_vector, patch_matrix

    # Query embedding

    def embed_query(self, query: str) -> np.ndarray:
        """Legacy: returns mean-pooled (128,) vector."""
        mean_vec, _ = self.embed_query_full(query)
        return mean_vec

    def embed_query_full(self, query: str) -> tuple:
        """
        Returns:
            mean_vector:   (128,)   for ChromaDB candidate retrieval
            token_matrix:  (M, 128) for MaxSim scoring
        """
        batch = self.processor.process_queries([query]).to(self.model.device)

        with torch.no_grad():
            embeddings = self.model(**batch)  # (1, M, 128)

        token_matrix = embeddings[0].cpu().float().numpy()  # (M, 128)
        mean_vector  = token_matrix.mean(axis=0)            # (128,)
        return mean_vector, token_matrix
