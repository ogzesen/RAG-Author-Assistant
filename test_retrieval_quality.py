#!/usr/bin/env python3
"""
Diagnostic tool to test and improve retrieval quality.

This script helps you:
1. See exactly what chunks are being retrieved for a query
2. Test different retrieval settings
3. Identify why "Bağlamda yeterli bilgi yok" errors occur

Usage:
    python test_retrieval_quality.py
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

import config
from src.rag.embeddings import EmbeddingManager
from src.rag.vectorstore import VectorStoreManager
from src.rag.retriever import RAGRetriever


def diagnose_retrieval(query: str, top_k: int = 10):
    """Show detailed retrieval results for a query."""
    print(f"\n{'='*60}")
    print(f"QUERY: {query}")
    print(f"{'='*60}")
    
    # Initialize components
    embedding_manager = EmbeddingManager(model_name=config.EMBEDDING_MODEL)
    vectorstore = VectorStoreManager(
        persist_directory=config.VECTORDB_DIR,
        embedding_manager=embedding_manager
    )
    
    # Check collection stats
    stats = vectorstore.get_collection_stats()
    print(f"\nVector store has {stats['document_count']} chunks")
    
    if stats['document_count'] == 0:
        print("ERROR: No documents in vector store! Run ingestion first.")
        return
    
    # Raw vector search (no reranking)
    print(f"\n--- RAW VECTOR SEARCH (top {top_k}) ---")
    raw_results = vectorstore.search(query, top_k=top_k)
    
    for i, result in enumerate(raw_results, 1):
        source = result['metadata'].get('source', 'unknown')
        chunk_idx = result['metadata'].get('chunk_index', '?')
        similarity = result['similarity']
        content = result['content']
        
        print(f"\n[{i}] Similarity: {similarity:.4f} | Source: {source} (chunk {chunk_idx})")
        print(f"    Content preview: {content[:200]}...")
        
        # Check if content is relevant
        query_words = set(query.lower().split())
        content_lower = content.lower()
        matching_words = [w for w in query_words if w in content_lower]
        print(f"    Matching query words: {matching_words}")
    
    # With reranking
    print(f"\n--- WITH RERANKING (top 5) ---")
    retriever = RAGRetriever(
        vectorstore=vectorstore,
        reranker_model=config.RERANKER_MODEL,
        use_reranker=True
    )
    
    reranked = retriever.retrieve(query, top_k_initial=top_k, top_k_final=5)
    
    for i, result in enumerate(reranked, 1):
        source = result['metadata'].get('source', 'unknown')
        similarity = result.get('similarity', 0)
        rerank_score = result.get('rerank_score', 0)
        content = result['content']
        
        print(f"\n[{i}] Rerank: {rerank_score:.4f} | Vector: {similarity:.4f} | Source: {source}")
        print(f"    Content: {content[:300]}...")


def test_embedding_quality():
    """Test if embeddings capture semantic similarity well."""
    print("\n" + "="*60)
    print("EMBEDDING QUALITY TEST")
    print("="*60)
    
    embedding_manager = EmbeddingManager(model_name=config.EMBEDDING_MODEL)
    
    # Test pairs - should be similar
    similar_pairs = [
        ("Aşk nedir?", "Sevgi hakkında ne düşünüyorsun?"),
        ("Yazar İstanbul'u nasıl anlatıyor?", "Kitapta İstanbul tasvirleri"),
        ("Hayatın anlamı", "Varoluşun sebebi"),
    ]
    
    # Test pairs - should be different
    different_pairs = [
        ("Aşk nedir?", "Bugün hava nasıl?"),
        ("Yazar kimdir?", "Matematik formülleri"),
    ]
    
    print("\nSimilar pairs (should have HIGH similarity):")
    for q1, q2 in similar_pairs:
        emb1 = embedding_manager.embed_query(q1)
        emb2 = embedding_manager.embed_query(q2)
        sim = embedding_manager.similarity(emb1, emb2)
        status = "✓" if sim > 0.7 else "✗ LOW!"
        print(f"  {status} '{q1}' vs '{q2}': {sim:.3f}")
    
    print("\nDifferent pairs (should have LOW similarity):")
    for q1, q2 in different_pairs:
        emb1 = embedding_manager.embed_query(q1)
        emb2 = embedding_manager.embed_query(q2)
        sim = embedding_manager.similarity(emb1, emb2)
        status = "✓" if sim < 0.5 else "✗ HIGH!"
        print(f"  {status} '{q1}' vs '{q2}': {sim:.3f}")


def interactive_test():
    """Interactive mode to test queries."""
    print("\n" + "="*60)
    print("INTERACTIVE RETRIEVAL TEST")
    print("Type queries to see what gets retrieved. Type 'quit' to exit.")
    print("="*60)
    
    # Initialize once
    embedding_manager = EmbeddingManager(model_name=config.EMBEDDING_MODEL)
    vectorstore = VectorStoreManager(
        persist_directory=config.VECTORDB_DIR,
        embedding_manager=embedding_manager
    )
    retriever = RAGRetriever(
        vectorstore=vectorstore,
        reranker_model=config.RERANKER_MODEL,
        use_reranker=True
    )
    
    while True:
        query = input("\nQuery: ").strip()
        if query.lower() in ['quit', 'exit', 'q']:
            break
        if not query:
            continue
        
        # Get results with context
        result = retriever.retrieve_with_context(query, top_k=5)
        
        if result['has_results']:
            print(f"\n--- Retrieved Context ---")
            print(result['context'][:1500])
            print(f"\n--- Sources ---")
            for src in result['sources']:
                print(f"  [{src['index']}] {src['source']} (score: {src['score']:.3f})")
        else:
            print("No results found!")


def main():
    print("="*60)
    print("RETRIEVAL QUALITY DIAGNOSTICS")
    print("="*60)
    print(f"\nCurrent settings:")
    print(f"  Embedding model: {config.EMBEDDING_MODEL}")
    print(f"  Chunk size: {config.CHUNK_SIZE}")
    print(f"  Chunk overlap: {config.CHUNK_OVERLAP}")
    print(f"  Top-K retrieval: {config.TOP_K_RETRIEVAL}")
    print(f"  Top-K rerank: {config.TOP_K_RERANK}")
    
    # Test embedding quality
    test_embedding_quality()
    
    # Test some sample queries
    sample_queries = [
        "aşk",
        "Yazar aşk hakkında ne düşünüyor?",
        "İstanbul",
    ]
    
    print("\n" + "="*60)
    print("SAMPLE QUERY TESTS")
    print("="*60)
    
    for query in sample_queries:
        diagnose_retrieval(query, top_k=5)
    
    # Interactive mode
    print("\n" + "="*60)
    choice = input("Enter interactive mode? (y/n): ").strip().lower()
    if choice == 'y':
        interactive_test()


if __name__ == "__main__":
    main()
