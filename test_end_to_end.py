#!/usr/bin/env python3
"""
End-to-end test script for the Turkish Author RAG Agent.

This script tests all components together:
1. Ingestion pipeline
2. RAG retrieval and generation
3. Agentic tools (email, calendar)
4. CLI interaction simulation

Usage:
    python test_end_to_end.py
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

import config
from src.ingestion import DocumentLoader, TextChunker
from src.rag import EmbeddingManager, VectorStoreManager, RAGRetriever, RAGChain
from src.agents import TurkishAuthorAgent, EmailTool, CalendarTool


def check_prerequisites():
    """Check if all prerequisites are met."""
    print("="*60)
    print("CHECKING PREREQUISITES")
    print("="*60)
    
    issues = []
    
    # Check documents
    doc_count = 0
    if config.DOCUMENTS_DIR.exists():
        doc_count = len(list(config.DOCUMENTS_DIR.glob("*.pdf"))) + \
                   len(list(config.DOCUMENTS_DIR.glob("*.docx")))
    
    if doc_count == 0:
        issues.append(f"No documents found in {config.DOCUMENTS_DIR}")
    else:
        print(f"✓ Found {doc_count} documents")
    
    # Check vector store
    try:
        embedding_manager = EmbeddingManager(model_name=config.EMBEDDING_MODEL)
        vectorstore = VectorStoreManager(
            persist_directory=config.VECTORDB_DIR,
            embedding_manager=embedding_manager
        )
        stats = vectorstore.get_collection_stats()
        if stats["document_count"] == 0:
            issues.append("Vector store is empty - run ingestion first")
        else:
            print(f"✓ Vector store has {stats['document_count']} chunks")
    except Exception as e:
        issues.append(f"Vector store error: {e}")
    
    # Check Ollama
    try:
        from langchain_ollama import OllamaLLM
        llm = OllamaLLM(model=config.OLLAMA_MODEL, base_url=config.OLLAMA_BASE_URL)
        llm.invoke("Merhaba")
        print(f"✓ Ollama is running with {config.OLLAMA_MODEL}")
    except Exception as e:
        issues.append(f"Ollama not available: {e}")
    
    if issues:
        print("\n⚠️ ISSUES FOUND:")
        for issue in issues:
            print(f"  - {issue}")
        return False
    
    print("\n✓ All prerequisites met!")
    return True


def test_rag_query():
    """Test RAG query functionality."""
    print("\n" + "="*60)
    print("TEST: RAG Query")
    print("="*60)
    
    # Initialize components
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
    chain = RAGChain(
        retriever=retriever,
        model_name=config.OLLAMA_MODEL,
        base_url=config.OLLAMA_BASE_URL,
        author_name=config.AUTHOR_NAME
    )
    
    # Test query
    query = "Yazar aşk hakkında ne düşünüyor?"
    print(f"\nQuery: {query}")
    
    result = chain.query(query, top_k=3)
    
    print(f"\nAnswer (first 500 chars):")
    print(result["answer"][:500])
    print(f"\nRetrieval success: {result.get('retrieval_success', False)}")
    print(f"Sources: {result.get('num_sources', 0)}")
    
    return result.get('retrieval_success', False)


def test_summarization():
    """Test summarization functionality."""
    print("\n" + "="*60)
    print("TEST: Summarization")
    print("="*60)
    
    # Initialize components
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
    chain = RAGChain(
        retriever=retriever,
        model_name=config.OLLAMA_MODEL,
        base_url=config.OLLAMA_BASE_URL,
        author_name=config.AUTHOR_NAME
    )
    
    # Test summarization
    topic = "yazarın eserleri"
    print(f"\nTopic: {topic}")
    
    result = chain.summarize(topic, top_k=5)
    
    print(f"\nSummary (first 500 chars):")
    print(result["summary"][:500])
    print(f"\nSuccess: {result.get('success', False)}")
    
    return result.get('success', False)


def test_agent_with_tools():
    """Test agent with email and calendar tools."""
    print("\n" + "="*60)
    print("TEST: Agent with Tools")
    print("="*60)
    
    # Initialize components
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
    chain = RAGChain(
        retriever=retriever,
        model_name=config.OLLAMA_MODEL,
        base_url=config.OLLAMA_BASE_URL,
        author_name=config.AUTHOR_NAME
    )
    
    # Create agent
    agent = TurkishAuthorAgent(
        rag_chain=chain,
        email_tool=EmailTool(simulate=True),
        calendar_tool=CalendarTool(),
        author_name=config.AUTHOR_NAME
    )
    
    # Test scenarios
    test_cases = [
        {
            "input": "Yazar aşk hakkında ne düşünüyor?",
            "expected_tools": ["RAG"]
        },
        {
            "input": "Yazarın aşk görüşlerini özetle ve mail at",
            "expected_tools": ["RAG", "EMAIL"]
        },
        {
            "input": "Yarın saat 10'da okuma seansı planla",
            "expected_tools": ["CALENDAR"]
        }
    ]
    
    all_passed = True
    
    for i, test in enumerate(test_cases, 1):
        print(f"\n--- Test Case {i} ---")
        print(f"Input: {test['input']}")
        print(f"Expected tools: {test['expected_tools']}")
        
        result = agent.process(test["input"])
        
        print(f"Actual tools: {result['tools_used']}")
        print(f"Self-check passed: {result['self_check']['passed']}")
        
        if not result['self_check']['passed']:
            print(f"Issues: {result['self_check']['issues']}")
            all_passed = False
        
        print(f"Response preview: {result['final_response'][:200]}...")
        
        # Check if files were created
        for tool_output in result.get("tool_outputs", []):
            if tool_output["result"].get("filepath"):
                print(f"Created file: {tool_output['result']['filepath']}")
    
    return all_passed


def test_demo_scenarios():
    """Run demo scenarios for presentation."""
    print("\n" + "="*60)
    print("DEMO SCENARIOS")
    print("="*60)
    
    # Initialize agent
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
    chain = RAGChain(
        retriever=retriever,
        model_name=config.OLLAMA_MODEL,
        base_url=config.OLLAMA_BASE_URL,
        author_name=config.AUTHOR_NAME
    )
    agent = TurkishAuthorAgent(
        rag_chain=chain,
        email_tool=EmailTool(simulate=True),
        calendar_tool=CalendarTool(),
        author_name=config.AUTHOR_NAME
    )
    
    demo_queries = [
        "Yazar hakkında bilgi ver",
        "Yazarın en önemli temaları nelerdir?",
        "Bu konuları özetle ve mail at",
        "Hafta sonu için okuma seansı planla"
    ]
    
    print("\nRunning demo scenarios...")
    for i, query in enumerate(demo_queries, 1):
        print(f"\n{'='*40}")
        print(f"Demo {i}: {query}")
        print("="*40)
        
        result = agent.process(query)
        print(f"\nResponse:\n{result['final_response']}")
        print(f"\nTools used: {result['tools_used']}")


def main():
    print("="*60)
    print("END-TO-END TEST SUITE")
    print(f"Turkish Author RAG Agent - {config.AUTHOR_NAME}")
    print("="*60)
    
    # Check prerequisites
    if not check_prerequisites():
        print("\n❌ Prerequisites not met. Please fix issues and try again.")
        print("\nTo fix:")
        print("1. Add documents to data/documents/")
        print("2. Run: python test_ingestion.py")
        print("3. Ensure Ollama is running: ollama serve")
        return
    
    # Run tests
    results = {}
    
    try:
        results["rag_query"] = test_rag_query()
    except Exception as e:
        print(f"RAG Query test failed: {e}")
        results["rag_query"] = False
    
    try:
        results["summarization"] = test_summarization()
    except Exception as e:
        print(f"Summarization test failed: {e}")
        results["summarization"] = False
    
    try:
        results["agent_tools"] = test_agent_with_tools()
    except Exception as e:
        print(f"Agent tools test failed: {e}")
        results["agent_tools"] = False
    
    # Summary
    print("\n" + "="*60)
    print("TEST RESULTS SUMMARY")
    print("="*60)
    
    for test_name, passed in results.items():
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"  {test_name}: {status}")
    
    all_passed = all(results.values())
    
    if all_passed:
        print("\n✅ ALL TESTS PASSED!")
        
        # Ask to run demo
        choice = input("\nRun demo scenarios? (y/n): ").strip().lower()
        if choice == 'y':
            test_demo_scenarios()
    else:
        print("\n❌ SOME TESTS FAILED - Review output above")
    
    print("\n" + "="*60)
    print("Test suite complete.")
    print("="*60)


if __name__ == "__main__":
    main()
