import torch
import numpy as np
from PIL import Image
from colpali_engine.models import ColQwen2, ColQwen2Processor

from utils.logging_config import get_logger, Timer

logger = get_logger(__name__)


class PageEmbedder:
    """
    Wraps ColQwen2 for embedding page images and text queries.
    """

    EMBEDDING_DIM = 128

    def __init__(self, model_name: str = "vidore/colqwen2-v1.0"):
        logger.info(f"Loading ColQwen2 from {model_name}")

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Device: {self.device}")

        try:
            with Timer() as t:
                self.model = ColQwen2.from_pretrained(
                    model_name,
                    torch_dtype=torch.float32,
                    device_map={"": self.device}
                ).eval()
                self.processor = ColQwen2Processor.from_pretrained(model_name)
            logger.info(f"ColQwen2 loaded in {t.elapsed}s")

        except Exception as e:
            logger.error(f"Failed to load ColQwen2: {e}")
            raise

    def embed_page_full(self, image_path: str) -> tuple:
        """
        Returns:
            mean_vector:   (128,)   for ChromaDB storage
            patch_matrix:  (N, 128) for MaxSim reranking
        """
        try:
            image = Image.open(image_path).convert("RGB")
        except FileNotFoundError:
            logger.error(f"Image not found: {image_path}")
            raise
        except Exception as e:
            logger.error(f"Failed to open image {image_path}: {e}")
            raise

        try:
            batch = self.processor.process_images([image]).to(self.model.device)
            with torch.no_grad():
                embeddings = self.model(**batch)
            patch_matrix = embeddings[0].cpu().float().numpy()
            mean_vector  = patch_matrix.mean(axis=0)
            return mean_vector, patch_matrix
        except Exception as e:
            logger.error(f"Failed to embed page {image_path}: {e}")
            raise

    def embed_page(self, image_path: str) -> np.ndarray:
        mean_vec, _ = self.embed_page_full(image_path)
        return mean_vec

    def embed_query_full(self, query: str) -> tuple:
        """
        Returns:
            mean_vector:   (128,)   for ChromaDB candidate retrieval
            token_matrix:  (M, 128) for MaxSim reranking
        """
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")

        try:
            batch = self.processor.process_queries([query]).to(self.model.device)
            with torch.no_grad():
                embeddings = self.model(**batch)
            token_matrix = embeddings[0].cpu().float().numpy()
            mean_vector  = token_matrix.mean(axis=0)
            return mean_vector, token_matrix
        except Exception as e:
            logger.error(f"Failed to embed query '{query[:50]}': {e}")
            raise

    def embed_query(self, query: str) -> np.ndarray:
        mean_vec, _ = self.embed_query_full(query)
        return mean_vec