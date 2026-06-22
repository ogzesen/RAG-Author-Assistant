"""Retriever with reranking support and query expansion."""

import os
from typing import List, Dict, Any, Optional
from sentence_transformers import CrossEncoder
import re

from .vectorstore import VectorStoreManager


# Turkish query expansion - synonyms and related terms
TURKISH_EXPANSIONS = {
    "aşk": ["sevgi", "aşık", "sevmek", "muhabbet", "tutku"],
    "sevgi": ["aşk", "muhabbet", "şefkat", "merhamet"],
    "hayat": ["yaşam", "ömür", "hayatı", "yaşamak"],
    "ölüm": ["vefat", "son", "ölmek", "ahiret"],
    "mutluluk": ["saadet", "sevinç", "neşe", "huzur"],
    "üzüntü": ["keder", "hüzün", "acı", "elem"],
    "insan": ["insanlık", "beşer", "kişi", "birey"],
    "kadın": ["hanım", "bayan", "dişi", "anne"],
    "erkek": ["adam", "bay", "baba"],
    "çocuk": ["evlat", "yavru", "küçük"],
    "anne": ["ana", "valide", "annelik"],
    "baba": ["peder", "ata", "babalık"],
    "güzel": ["hoş", "latif", "zarif", "güzellik"],
    "kötü": ["fena", "çirkin", "berbat"],
    "büyük": ["ulu", "kocaman", "azim"],
    "küçük": ["ufak", "minik", "cüce"],
    "eski": ["kadim", "antik", "geçmiş"],
    "yeni": ["taze", "modern", "güncel"],
    "doğa": ["tabiat", "çevre", "yeşil"],
    "deniz": ["derya", "okyanus", "dalga"],
    "dağ": ["tepe", "zirve", "yamaç"],
    "şehir": ["kent", "belde", "metropol"],
    "köy": ["kır", "taşra", "kasaba"],
    "istanbul": ["İstanbul", "konstantinopolis", "bizans"],
    "türkiye": ["Türkiye", "anadolu", "vatan"],
    "kitap": ["eser", "yapıt", "roman", "hikaye"],
    "yazar": ["müellif", "kalem", "edebiyatçı"],
    "şiir": ["nazım", "manzume", "dize"],
    "hikaye": ["öykü", "masal", "anlatı"],
    "roman": ["kurgu", "anlatı"],
}


class RAGRetriever:
    """Retriever with optional cross-encoder reranking and query expansion."""
    
    def __init__(
        self,
        vectorstore: VectorStoreManager,
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        use_reranker: bool = True,
        use_query_expansion: bool = True,
        min_similarity_threshold: float = 0.3
    ):
        """Initialize the retriever.
        
        Args:
            vectorstore: Vector store manager for initial retrieval.
            reranker_model: Cross-encoder model for reranking.
            use_reranker: Whether to use reranking.
            use_query_expansion: Whether to expand queries with synonyms.
            min_similarity_threshold: Minimum similarity to include results.
        """
        self.vectorstore = vectorstore
        self.reranker_model = reranker_model
        self.use_reranker = use_reranker
        self.use_query_expansion = use_query_expansion
        self.min_similarity_threshold = min_similarity_threshold
        self._reranker = None
        
    @property
    def reranker(self) -> CrossEncoder:
        """Lazy load the reranker model."""
        if self._reranker is None and self.use_reranker:
            print(f"Loading reranker model: {self.reranker_model}")
            # Try loading from cache first (offline mode)
            try:
                os.environ['HF_HUB_OFFLINE'] = '1'
                os.environ['TRANSFORMERS_OFFLINE'] = '1'
                self._reranker = CrossEncoder(
                    self.reranker_model,
                    model_kwargs={"local_files_only": True}
                )
                print("Reranker model loaded from cache")
            except Exception as e:
                print(f"Cache load failed ({e}), trying online...")
                os.environ.pop('HF_HUB_OFFLINE', None)
                os.environ.pop('TRANSFORMERS_OFFLINE', None)
                self._reranker = CrossEncoder(self.reranker_model)
                print("Reranker model loaded successfully")
        return self._reranker
    
    def expand_query(self, query: str) -> str:
        """Expand query with Turkish synonyms.
        
        Args:
            query: Original query.
            
        Returns:
            Expanded query with synonyms.
        """
        if not self.use_query_expansion:
            return query
        
        words = query.lower().split()
        expanded_terms = []
        
        for word in words:
            # Clean word
            clean_word = re.sub(r'[^\w]', '', word)
            if clean_word in TURKISH_EXPANSIONS:
                # Add first 2 synonyms
                synonyms = TURKISH_EXPANSIONS[clean_word][:2]
                expanded_terms.extend(synonyms)
        
        if expanded_terms:
            return f"{query} {' '.join(expanded_terms)}"
        return query
    
    def retrieve(
        self,
        query: str,
        top_k_initial: int = 10,
        top_k_final: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None,
        expand_query: bool = True
    ) -> List[Dict[str, Any]]:
        """Retrieve relevant documents with optional reranking.
        
        Args:
            query: Search query.
            top_k_initial: Number of candidates for initial retrieval.
            top_k_final: Number of results after reranking.
            filter_metadata: Optional metadata filter.
            expand_query: Whether to use query expansion.
            
        Returns:
            List of retrieved documents with scores.
        """
        # Optionally expand query
        search_query = self.expand_query(query) if expand_query else query
        
        # Initial retrieval using vector search
        candidates = self.vectorstore.search(
            query=search_query,
            top_k=top_k_initial,
            filter_metadata=filter_metadata
        )
        
        if not candidates:
            return []
        
        # Filter by minimum similarity
        candidates = [
            c for c in candidates 
            if c.get("similarity", 0) >= self.min_similarity_threshold
        ]
        
        if not candidates:
            return []
        
        # Rerank if enabled
        if self.use_reranker and self.reranker is not None:
            candidates = self._rerank(query, candidates, top_k_final)
        else:
            # Just take top_k_final without reranking
            candidates = candidates[:top_k_final]
        
        return candidates
    
    def _rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int
    ) -> List[Dict[str, Any]]:
        """Rerank candidates using cross-encoder.
        
        Args:
            query: Original query.
            candidates: List of candidate documents.
            top_k: Number of top results to return.
            
        Returns:
            Reranked list of documents.
        """
        if not candidates:
            return []
        
        # Prepare pairs for cross-encoder
        pairs = [(query, doc["content"]) for doc in candidates]
        
        # Get reranking scores
        scores = self.reranker.predict(pairs)
        
        # Add rerank scores to candidates
        for i, candidate in enumerate(candidates):
            candidate["rerank_score"] = float(scores[i])
        
        # Sort by rerank score (descending)
        reranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
        
        return reranked[:top_k]
    
    def retrieve_with_context(
        self,
        query: str,
        top_k: int = 5
    ) -> Dict[str, Any]:
        """Retrieve documents and format as context with citations.
        
        Args:
            query: Search query.
            top_k: Number of results to return.
            
        Returns:
            Dictionary with formatted context and source documents.
        """
        results = self.retrieve(query=query, top_k_final=top_k)
        
        if not results:
            return {
                "context": "",
                "sources": [],
                "has_results": False,
                "query_used": query
            }
        
        # Format context with citations - include rich metadata
        context_parts = []
        sources = []
        
        for i, result in enumerate(results, start=1):
            metadata = result.get("metadata", {})
            source = metadata.get("source", "Bilinmeyen Kaynak")
            chunk_idx = metadata.get("chunk_index", "?")
            content = result.get("content", "")
            
            # Build citation with more detail
            citation_header = f"[Kaynak {i}] {source}"
            if chunk_idx != "?":
                citation_header += f" (Bölüm {chunk_idx + 1})"
            
            context_parts.append(f"{citation_header}\n{content}")
            
            # Calculate combined score
            rerank_score = result.get("rerank_score", 0)
            vector_score = result.get("similarity", 0)
            combined_score = rerank_score if rerank_score else vector_score
            
            sources.append({
                "index": i,
                "source": source,
                "chunk_index": chunk_idx,
                "content_preview": content[:300] + "..." if len(content) > 300 else content,
                "full_content": content,
                "metadata": metadata,
                "vector_score": vector_score,
                "rerank_score": rerank_score,
                "score": combined_score
            })
        
        return {
            "context": "\n\n---\n\n".join(context_parts),
            "sources": sources,
            "has_results": True,
            "query_used": query,
            "num_results": len(results)
        }
    
    def retrieve_multi_query(
        self,
        queries: List[str],
        top_k_per_query: int = 3,
        deduplicate: bool = True
    ) -> Dict[str, Any]:
        """Retrieve using multiple query variations.
        
        Args:
            queries: List of query variations.
            top_k_per_query: Results per query.
            deduplicate: Remove duplicate chunks.
            
        Returns:
            Combined results from all queries.
        """
        all_results = []
        seen_ids = set()
        
        for query in queries:
            results = self.retrieve(query=query, top_k_final=top_k_per_query)
            
            for result in results:
                doc_id = result.get("id", "")
                if deduplicate and doc_id in seen_ids:
                    continue
                seen_ids.add(doc_id)
                all_results.append(result)
        
        # Sort by score and take top results
        all_results.sort(
            key=lambda x: x.get("rerank_score", x.get("similarity", 0)),
            reverse=True
        )
        
        return all_results[:top_k_per_query * 2]  # Return more results for multi-query
