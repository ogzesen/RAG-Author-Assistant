#!/usr/bin/env python3
"""
Test script for the document ingestion pipeline.

This script tests:
1. Document loading (PDF and Word files)
2. Text chunking
3. Embedding generation
4. Vector store operations

Usage:
    1. First install dependencies: pip install -r requirements.txt
    2. Place some PDF or Word files in data/documents/
    3. Run: python test_ingestion.py
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

import config
from src.ingestion.document_loader import DocumentLoader
from src.ingestion.chunker import TextChunker
from src.rag.embeddings import EmbeddingManager
from src.rag.vectorstore import VectorStoreManager


def test_document_loader():
    """Test document loading."""
    print("\n" + "="*50)
    print("TEST 1: Document Loader")
    print("="*50)
    
    loader = DocumentLoader(config.DOCUMENTS_DIR)
    stats = loader.get_document_stats()
    
    print(f"Documents directory: {config.DOCUMENTS_DIR}")
    print(f"Total files: {stats['total_files']}")
    print(f"PDF files: {stats['pdf_files']}")
    print(f"Word files: {stats['word_files']}")
    
    if stats['total_files'] == 0:
        print("\n[!] No documents found!")
        print(f"Please add PDF or Word files to: {config.DOCUMENTS_DIR}")
        return None
    
    print("\nLoading documents...")
    documents = loader.load_all()
    
    for doc in documents:
        source = doc['metadata']['source']
        content_preview = doc['content'][:200].replace('\n', ' ')
        print(f"\n[DOC] {source}")
        print(f"   Preview: {content_preview}...")
    
    return documents


def test_chunker(documents):
    """Test text chunking."""
    print("\n" + "="*50)
    print("TEST 2: Text Chunker")
    print("="*50)
    
    if not documents:
        print("[!] No documents to chunk")
        return None
    
    chunker = TextChunker(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP
    )
    
    print(f"Chunk size: {config.CHUNK_SIZE} characters")
    print(f"Chunk overlap: {config.CHUNK_OVERLAP} characters")
    
    chunks = chunker.chunk_documents(documents)
    stats = chunker.get_chunk_stats(chunks)
    
    print(f"\nTotal chunks: {stats['total_chunks']}")
    print(f"Average chunk size: {stats['avg_chunk_size']:.0f} characters")
    print(f"Min chunk size: {stats['min_chunk_size']} characters")
    print(f"Max chunk size: {stats['max_chunk_size']} characters")
    
    # Show first few chunks
    print("\nSample chunks:")
    for i, chunk in enumerate(chunks[:3]):
        source = chunk['metadata']['source']
        idx = chunk['metadata']['chunk_index']
        preview = chunk['content'][:100].replace('\n', ' ')
        print(f"\n  Chunk {i+1} (from {source}, index {idx}):")
        print(f"  {preview}...")
    
    return chunks


def test_embeddings():
    """Test embedding generation."""
    print("\n" + "="*50)
    print("TEST 3: Embedding Model")
    print("="*50)
    
    print(f"Loading model: {config.EMBEDDING_MODEL}")
    embedding_manager = EmbeddingManager(model_name=config.EMBEDDING_MODEL)
    
    # Test with sample text
    test_texts = [
        "Merhaba, bu bir test metnidir.",
        "Yazar aşk hakkında güzel şeyler yazmış.",
        "İstanbul'un sokakları tarihin izlerini taşır."
    ]
    
    print("\nGenerating embeddings for test texts...")
    for text in test_texts:
        embedding = embedding_manager.embed_text(text)
        print(f"\n  Text: '{text[:50]}...'")
        print(f"  Embedding dimension: {len(embedding)}")
        print(f"  First 5 values: {embedding[:5]}")
    
    # Test similarity
    emb1 = embedding_manager.embed_text("Aşk güzel bir duygudur")
    emb2 = embedding_manager.embed_text("Sevgi hayatın anlamıdır")
    emb3 = embedding_manager.embed_text("Bugün hava çok güzel")
    
    sim_related = embedding_manager.similarity(emb1, emb2)
    sim_unrelated = embedding_manager.similarity(emb1, emb3)
    
    print(f"\nSimilarity test:")
    print(f"  'Aşk güzel bir duygudur' vs 'Sevgi hayatın anlamıdır': {sim_related:.3f}")
    print(f"  'Aşk güzel bir duygudur' vs 'Bugün hava çok güzel': {sim_unrelated:.3f}")
    
    return embedding_manager


def test_vectorstore(chunks, embedding_manager):
    """Test vector store operations."""
    print("\n" + "="*50)
    print("TEST 4: Vector Store (ChromaDB)")
    print("="*50)
    
    if not chunks:
        print("[!] No chunks to store")
        return None
    
    print(f"Persist directory: {config.VECTORDB_DIR}")
    
    vectorstore = VectorStoreManager(
        persist_directory=config.VECTORDB_DIR,
        embedding_manager=embedding_manager
    )
    
    # Clear existing data for clean test
    print("\nClearing existing collection...")
    vectorstore.clear_collection()
    
    # Add documents
    print(f"\nAdding {len(chunks)} chunks to vector store...")
    vectorstore.add_documents(chunks)
    
    # Get stats
    stats = vectorstore.get_collection_stats()
    print(f"\nCollection stats:")
    print(f"  Name: {stats['collection_name']}")
    print(f"  Document count: {stats['document_count']}")
    
    # Test search
    test_queries = [
        "aşk",
        "İstanbul",
        "yazar"
    ]
    
    print("\nTesting search...")
    for query in test_queries:
        results = vectorstore.search(query, top_k=2)
        print(f"\n  Query: '{query}'")
        if results:
            for i, result in enumerate(results):
                source = result['metadata'].get('source', 'unknown')
                sim = result['similarity']
                preview = result['content'][:80].replace('\n', ' ')
                print(f"    Result {i+1}: (sim={sim:.3f}, source={source})")
                print(f"      {preview}...")
        else:
            print("    No results found")
    
    return vectorstore


def main():
    print("="*50)
    print("INGESTION PIPELINE TEST")
    print("="*50)
    
    # Test 1: Document Loading
    documents = test_document_loader()
    
    if not documents:
        print("\n" + "="*50)
        print("[!] Cannot continue without documents.")
        print("Please add PDF or Word files to data/documents/")
        print("="*50)
        
        # Still test embeddings
        print("\nTesting embeddings without documents...")
        test_embeddings()
        return
    
    # Test 2: Chunking
    chunks = test_chunker(documents)
    
    # Test 3: Embeddings
    embedding_manager = test_embeddings()
    
    # Test 4: Vector Store
    if chunks:
        test_vectorstore(chunks, embedding_manager)
    
    print("\n" + "="*50)
    print("[OK] INGESTION PIPELINE TEST COMPLETE")
    print("="*50)
    print("\nNext steps:")
    print("1. Add your Turkish author's documents to data/documents/")
    print("2. Run: python main.py ingest")
    print("3. Run: python main.py chat")


if __name__ == "__main__":
    main()
