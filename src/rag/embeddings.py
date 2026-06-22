"""Embedding model management for multilingual text."""

import os
from typing import List
from sentence_transformers import SentenceTransformer
import numpy as np


class EmbeddingManager:
    """Manage embedding models for text vectorization."""
    
    def __init__(self, model_name: str = "intfloat/multilingual-e5-small"):
        """Initialize the embedding manager.
        
        Args:
            model_name: Name of the sentence-transformer model to use.
        """
        self.model_name = model_name
        self._model = None
        
    @property
    def model(self) -> SentenceTransformer:
        """Lazy load the embedding model."""
        if self._model is None:
            print(f"Loading embedding model: {self.model_name}")
            # Try loading from cache first (offline mode)
            try:
                # Set environment variable to prefer offline mode
                os.environ['HF_HUB_OFFLINE'] = '1'
                os.environ['TRANSFORMERS_OFFLINE'] = '1'
                self._model = SentenceTransformer(
                    self.model_name,
                    local_files_only=True
                )
                print("Embedding model loaded from cache")
            except Exception as e:
                print(f"Cache load failed ({e}), trying online...")
                # Reset offline mode and try with internet
                os.environ.pop('HF_HUB_OFFLINE', None)
                os.environ.pop('TRANSFORMERS_OFFLINE', None)
                self._model = SentenceTransformer(self.model_name)
                print("Embedding model loaded successfully")
        return self._model
    
    def embed_text(self, text: str) -> List[float]:
        """Embed a single text.
        
        Args:
            text: Text to embed.
            
        Returns:
            Embedding vector as a list of floats.
        """
        # For E5 models, we need to add the query/passage prefix
        if "e5" in self.model_name.lower():
            text = f"query: {text}"
        
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding.tolist()
    
    def embed_texts(self, texts: List[str], is_query: bool = False) -> List[List[float]]:
        """Embed multiple texts.
        
        Args:
            texts: List of texts to embed.
            is_query: Whether these are queries (vs documents).
            
        Returns:
            List of embedding vectors.
        """
        # For E5 models, add appropriate prefix
        if "e5" in self.model_name.lower():
            prefix = "query: " if is_query else "passage: "
            texts = [f"{prefix}{text}" for text in texts]
        
        embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
        return embeddings.tolist()
    
    def embed_query(self, query: str) -> List[float]:
        """Embed a query text.
        
        Args:
            query: Query text to embed.
            
        Returns:
            Embedding vector as a list of floats.
        """
        if "e5" in self.model_name.lower():
            query = f"query: {query}"
        
        embedding = self.model.encode(query, convert_to_numpy=True)
        return embedding.tolist()
    
    def embed_documents(self, documents: List[str]) -> List[List[float]]:
        """Embed document texts.
        
        Args:
            documents: List of document texts to embed.
            
        Returns:
            List of embedding vectors.
        """
        if "e5" in self.model_name.lower():
            documents = [f"passage: {doc}" for doc in documents]
        
        embeddings = self.model.encode(documents, convert_to_numpy=True, show_progress_bar=True)
        return embeddings.tolist()
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of the embeddings.
        
        Returns:
            Embedding dimension.
        """
        return self.model.get_sentence_embedding_dimension()
    
    def similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        """Compute cosine similarity between two embeddings.
        
        Args:
            embedding1: First embedding vector.
            embedding2: Second embedding vector.
            
        Returns:
            Cosine similarity score.
        """
        vec1 = np.array(embedding1)
        vec2 = np.array(embedding2)
        
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return float(dot_product / (norm1 * norm2))
