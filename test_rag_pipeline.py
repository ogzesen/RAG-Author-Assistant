#!/usr/bin/env python3
"""
Test script for the complete RAG pipeline.

Tests:
1. Query expansion
2. Retrieval with reranking
3. RAG chain with citations
4. Summarization
5. Query verification

Usage:
    python test_rag_pipeline.py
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
from src.rag.chain import RAGChain


def test_query_expansion():
    """Test query expansion with Turkish synonyms."""
    print("\n" + "="*60)
    print("TEST 1: Query Expansion")
    print("="*60)
    
    # Create a minimal retriever just to test expansion
    embedding_manager = EmbeddingManager(model_name=config.EMBEDDING_MODEL)
    vectorstore = VectorStoreManager(
        persist_directory=config.VECTORDB_DIR,
        embedding_manager=embedding_manager
    )
    retriever = RAGRetriever(
        vectorstore=vectorstore,
        use_reranker=False,
        use_query_expansion=True
    )
    
    test_queries = [
        "aşk nedir",
        "İstanbul güzelliği",
        "hayatın anlamı",
        "yazar kimdir",
    ]
    
    print("\nQuery Expansion Results:")
    for query in test_queries:
        expanded = retriever.expand_query(query)
        print(f"\n  Original: '{query}'")
        print(f"  Expanded: '{expanded}'")


def test_retrieval_pipeline():
    """Test the full retrieval pipeline."""
    print("\n" + "="*60)
    print("TEST 2: Retrieval Pipeline")
    print("="*60)
    
    # Initialize components
    embedding_manager = EmbeddingManager(model_name=config.EMBEDDING_MODEL)
    vectorstore = VectorStoreManager(
        persist_directory=config.VECTORDB_DIR,
        embedding_manager=embedding_manager
    )
    
    stats = vectorstore.get_collection_stats()
    print(f"\nVector store: {stats['document_count']} chunks")
    
    if stats['document_count'] == 0:
        print("ERROR: No documents! Run test_ingestion.py first.")
        return None
    
    retriever = RAGRetriever(
        vectorstore=vectorstore,
        reranker_model=config.RERANKER_MODEL,
        use_reranker=True,
        use_query_expansion=True,
        min_similarity_threshold=0.3
    )
    
    # Test queries
    test_queries = [
        "Yazar aşk hakkında ne düşünüyor?",
        "Kitapta İstanbul nasıl anlatılıyor?",
    ]
    
    for query in test_queries:
        print(f"\n--- Query: '{query}' ---")
        
        result = retriever.retrieve_with_context(query, top_k=3)
        
        if result["has_results"]:
            print(f"Found {result['num_results']} results")
            
            for src in result["sources"]:
                print(f"\n  [{src['index']}] {src['source']}")
                print(f"      Vector Score: {src['vector_score']:.3f}")
                print(f"      Rerank Score: {src['rerank_score']:.3f}")
                print(f"      Preview: {src['content_preview'][:150]}...")
        else:
            print("No results found!")
    
    return retriever


def test_rag_chain(retriever: RAGRetriever):
    """Test the RAG chain with LLM."""
    print("\n" + "="*60)
    print("TEST 3: RAG Chain with LLM")
    print("="*60)
    
    if retriever is None:
        print("Skipping - no retriever available")
        return None
    
    # Initialize RAG chain
    print(f"\nInitializing RAG chain with {config.OLLAMA_MODEL}...")
    
    try:
        chain = RAGChain(
            retriever=retriever,
            model_name=config.OLLAMA_MODEL,
            base_url=config.OLLAMA_BASE_URL,
            author_name=config.AUTHOR_NAME
        )
    except Exception as e:
        print(f"ERROR: Could not initialize RAG chain: {e}")
        print("Make sure Ollama is running!")
        return None
    
    # Test basic query
    print("\n--- Basic Query Test ---")
    query = "Yazar aşk hakkında ne düşünüyor?"
    print(f"Query: {query}")
    
    result = chain.query(query, top_k=3)
    
    print(f"\nAnswer:")
    print(result["answer"][:500])
    print(f"\nSources used: {result.get('num_sources', 0)}")
    print(f"Retrieval success: {result.get('retrieval_success', False)}")
    
    return chain


def test_summarization(chain: RAGChain):
    """Test summarization capability."""
    print("\n" + "="*60)
    print("TEST 4: Summarization")
    print("="*60)
    
    if chain is None:
        print("Skipping - no chain available")
        return
    
    topic = "yazarın aşk anlayışı"
    print(f"\nSummarizing: '{topic}'")
    
    result = chain.summarize(topic, top_k=5)
    
    print(f"\nSummary:")
    print(result["summary"][:800])
    print(f"\nSuccess: {result.get('success', False)}")


def test_verification(chain: RAGChain):
    """Test query with verification."""
    print("\n" + "="*60)
    print("TEST 5: Query with Verification")
    print("="*60)
    
    if chain is None:
        print("Skipping - no chain available")
        return
    
    query = "Yazarın en önemli eseri hangisidir?"
    print(f"\nQuery: {query}")
    
    result = chain.query_with_verification(query, top_k=3)
    
    print(f"\nAnswer:")
    print(result["answer"][:500])
    print(f"\nVerification: {result.get('verification', 'N/A')}")
    print(f"Confidence: {result.get('confidence', 'N/A')}")


def interactive_mode(chain: RAGChain):
    """Interactive testing mode."""
    print("\n" + "="*60)
    print("INTERACTIVE RAG TEST")
    print("Type your questions. Commands: 'quit', 'summary <topic>'")
    print("="*60)
    
    if chain is None:
        print("Cannot start - chain not available")
        return
    
    while True:
        user_input = input("\nSoru: ").strip()
        
        if not user_input:
            continue
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            break
        
        if user_input.lower().startswith('summary '):
            topic = user_input[8:]
            print("\nÖzet oluşturuluyor...")
            result = chain.summarize(topic)
            print(f"\n{result['summary']}")
        else:
            print("\nYanıt hazırlanıyor...")
            result = chain.query(user_input, top_k=5)
            print(f"\n{result['answer']}")


def main():
    print("="*60)
    print("RAG PIPELINE TEST")
    print("="*60)
    print(f"\nConfiguration:")
    print(f"  LLM Model: {config.OLLAMA_MODEL}")
    print(f"  Embedding: {config.EMBEDDING_MODEL}")
    print(f"  Reranker: {config.RERANKER_MODEL}")
    print(f"  Top-K: {config.TOP_K_RETRIEVAL} -> {config.TOP_K_RERANK}")
    
    # Run tests
    test_query_expansion()
    retriever = test_retrieval_pipeline()
    chain = test_rag_chain(retriever)
    
    if chain:
        test_summarization(chain)
        test_verification(chain)
        
        # Ask for interactive mode
        print("\n" + "="*60)
        choice = input("Enter interactive mode? (y/n): ").strip().lower()
        if choice == 'y':
            interactive_mode(chain)
    
    print("\n" + "="*60)
    print("RAG PIPELINE TEST COMPLETE")
    print("="*60)


if __name__ == "__main__":
    main()
