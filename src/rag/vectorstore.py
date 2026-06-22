"""Vector store management using ChromaDB."""

from pathlib import Path
from typing import List, Dict, Any, Optional
import chromadb
from chromadb.config import Settings

from .embeddings import EmbeddingManager


class VectorStoreManager:
    """Manage vector storage and retrieval using ChromaDB."""
    
    def __init__(
        self, 
        persist_directory: Path,
        collection_name: str = "turkish_author",
        embedding_manager: Optional[EmbeddingManager] = None
    ):
        """Initialize the vector store manager.
        
        Args:
            persist_directory: Directory to persist the vector database.
            collection_name: Name of the ChromaDB collection.
            embedding_manager: Embedding manager for vectorization.
        """
        self.persist_directory = Path(persist_directory)
        self.collection_name = collection_name
        self.embedding_manager = embedding_manager or EmbeddingManager()
        
        # Initialize ChromaDB client with persistence
        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory),
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        
    def add_documents(self, chunks: List[Dict[str, Any]], batch_size: int = 5000) -> int:
        """Add document chunks to the vector store.
        
        Args:
            chunks: List of chunk dictionaries with 'content' and 'metadata'.
            batch_size: Maximum number of documents to add per batch (ChromaDB limit is 5461).
            
        Returns:
            Number of chunks added.
        """
        if not chunks:
            print("No chunks to add")
            return 0
        
        # Prepare data for ChromaDB
        ids = []
        documents = []
        metadatas = []
        
        for i, chunk in enumerate(chunks):
            # Create unique ID
            source = chunk.get("metadata", {}).get("source", "unknown")
            chunk_idx = chunk.get("metadata", {}).get("chunk_index", i)
            chunk_id = f"{source}_{chunk_idx}"
            
            ids.append(chunk_id)
            documents.append(chunk["content"])
            metadatas.append(chunk.get("metadata", {}))
        
        # Generate embeddings
        print(f"Generating embeddings for {len(documents)} chunks...")
        embeddings = self.embedding_manager.embed_documents(documents)
        
        # Add to collection in batches (ChromaDB has a limit of ~5461 per batch)
        total_batches = (len(chunks) + batch_size - 1) // batch_size
        print(f"Adding to vector store in {total_batches} batches...")
        
        for batch_idx in range(0, len(chunks), batch_size):
            batch_end = min(batch_idx + batch_size, len(chunks))
            batch_num = (batch_idx // batch_size) + 1
            
            print(f"  Batch {batch_num}/{total_batches}: adding {batch_end - batch_idx} chunks...")
            
            self.collection.add(
                ids=ids[batch_idx:batch_end],
                embeddings=embeddings[batch_idx:batch_end],
                documents=documents[batch_idx:batch_end],
                metadatas=metadatas[batch_idx:batch_end]
            )
        
        print(f"Added {len(chunks)} chunks to vector store")
        return len(chunks)
    
    def search(
        self, 
        query: str, 
        top_k: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """Search for similar documents.
        
        Args:
            query: Search query.
            top_k: Number of results to return.
            filter_metadata: Optional metadata filter.
            
        Returns:
            List of search results with documents and metadata.
        """
        # Generate query embedding
        query_embedding = self.embedding_manager.embed_query(query)
        
        # Search in collection
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=filter_metadata,
            include=["documents", "metadatas", "distances"]
        )
        
        # Format results
        search_results = []
        if results["ids"] and results["ids"][0]:
            for i, doc_id in enumerate(results["ids"][0]):
                result = {
                    "id": doc_id,
                    "content": results["documents"][0][i] if results["documents"] else "",
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "distance": results["distances"][0][i] if results["distances"] else 0,
                    "similarity": 1 - results["distances"][0][i] if results["distances"] else 1
                }
                search_results.append(result)
        
        return search_results
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the collection.
        
        Returns:
            Dictionary with collection statistics.
        """
        count = self.collection.count()
        
        return {
            "collection_name": self.collection_name,
            "document_count": count,
            "persist_directory": str(self.persist_directory)
        }
    
    def clear_collection(self) -> None:
        """Clear all documents from the collection."""
        # Delete and recreate the collection
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        print(f"Cleared collection: {self.collection_name}")
    
    def delete_by_source(self, source: str) -> None:
        """Delete all documents from a specific source.
        
        Args:
            source: Source filename to delete.
        """
        # Get IDs of documents from this source
        results = self.collection.get(
            where={"source": source},
            include=[]
        )
        
        if results["ids"]:
            self.collection.delete(ids=results["ids"])
            print(f"Deleted {len(results['ids'])} chunks from source: {source}")
