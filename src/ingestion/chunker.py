"""Text chunking strategies for document processing."""

from typing import List, Dict, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter


class TextChunker:
    """Chunk documents into smaller pieces for embedding."""
    
    def __init__(
        self, 
        chunk_size: int = 500, 
        chunk_overlap: int = 50,
        separators: List[str] | None = None
    ):
        """Initialize the text chunker.
        
        Args:
            chunk_size: Maximum size of each chunk in characters.
            chunk_overlap: Number of characters to overlap between chunks.
            separators: List of separators to use for splitting.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Default separators optimized for Turkish text
        self.separators = separators or [
            "\n\n",  # Paragraph breaks
            "\n",    # Line breaks
            ". ",    # Sentences
            "! ",    # Exclamations
            "? ",    # Questions
            "; ",    # Semicolons
            ", ",    # Commas
            " ",     # Words
            ""       # Characters
        ]
        
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=self.separators,
            length_function=len
        )
    
    def chunk_document(self, document: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Chunk a single document into smaller pieces.
        
        Args:
            document: Document dictionary with 'content' and 'metadata'.
            
        Returns:
            List of chunk dictionaries with content and metadata.
        """
        content = document.get("content", "")
        metadata = document.get("metadata", {})
        
        if not content.strip():
            return []
        
        # Split the text
        texts = self.splitter.split_text(content)
        
        # Create chunk documents with metadata
        chunks = []
        for i, text in enumerate(texts):
            chunk_metadata = {
                **metadata,
                "chunk_index": i,
                "total_chunks": len(texts),
                "chunk_size": len(text)
            }
            
            chunks.append({
                "content": text,
                "metadata": chunk_metadata
            })
        
        return chunks
    
    def chunk_documents(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Chunk multiple documents.
        
        Args:
            documents: List of document dictionaries.
            
        Returns:
            List of all chunk dictionaries.
        """
        all_chunks = []
        
        for doc in documents:
            chunks = self.chunk_document(doc)
            all_chunks.extend(chunks)
            source = doc.get("metadata", {}).get("source", "unknown")
            print(f"Chunked '{source}' into {len(chunks)} chunks")
        
        print(f"Total chunks created: {len(all_chunks)}")
        return all_chunks
    
    def get_chunk_stats(self, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Get statistics about the chunks.
        
        Args:
            chunks: List of chunk dictionaries.
            
        Returns:
            Dictionary with chunk statistics.
        """
        if not chunks:
            return {
                "total_chunks": 0,
                "avg_chunk_size": 0,
                "min_chunk_size": 0,
                "max_chunk_size": 0
            }
        
        sizes = [len(chunk["content"]) for chunk in chunks]
        
        return {
            "total_chunks": len(chunks),
            "avg_chunk_size": sum(sizes) / len(sizes),
            "min_chunk_size": min(sizes),
            "max_chunk_size": max(sizes),
            "total_characters": sum(sizes)
        }
