#!/usr/bin/env python3
"""
Test script for Prompt Optimization experiments.

This script demonstrates systematic prompt engineering:
1. Comparing different prompt versions
2. Testing few-shot selection
3. Evaluating structured outputs
4. Running controlled experiments

Usage:
    python test_prompt_optimization.py
"""

import sys
import json
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

import config
from src.prompts.prompt_optimizer import (
    PromptOptimizer, 
    PromptStrategy,
    StructuredOutputParser
)
from src.rag.embeddings import EmbeddingManager
from src.rag.vectorstore import VectorStoreManager
from src.rag.retriever import RAGRetriever
from langchain_ollama import OllamaLLM


def print_section(title: str):
    """Print a section header."""
    print(f"\n{'='*60}")
    print(f" {title}")
    print('='*60)


def test_prompt_versions():
    """Test and display available prompt versions."""
    print_section("PROMPT VERSIONS LIBRARY")
    
    optimizer = PromptOptimizer(author_name=config.AUTHOR_NAME)
    versions = optimizer.list_prompt_versions()
    
    for task, version_list in versions.items():
        print(f"\n[{task.upper()}]")
        for v in version_list:
            pv = optimizer.get_prompt_version(task, v)
            print(f"  - {v}: {pv.description} ({pv.strategy.value})")


def test_few_shot_selection():
    """Test dynamic few-shot example selection."""
    print_section("FEW-SHOT SELECTION")
    
    optimizer = PromptOptimizer(author_name=config.AUTHOR_NAME)
    
    test_queries = [
        "Ask nedir?",
        "Namaz nasil kilinir?",
        "Hutbede ne yapmali?",
        "Yazarin hayat felsefesi nedir?"
    ]
    
    for query in test_queries:
        print(f"\nQuery: {query}")
        examples = optimizer.select_few_shot_examples(query, num_examples=1)
        # Show first 200 chars
        print(f"Selected example: {examples[:200]}...")


def test_prompt_building():
    """Test building prompts with different strategies."""
    print_section("PROMPT BUILDING")
    
    optimizer = PromptOptimizer(author_name=config.AUTHOR_NAME)
    
    sample_context = """[Kaynak 1] AskiHutbeler-1.docx (Bolum 100)
Ask, Allah'a duyulan en yuce duygudur. Kulun Rabbi'ne baglanmasi askin ta kendisidir.

[Kaynak 2] AskiHutbeler-1.docx (Bolum 150)  
Sevgi olmadan iman tamam olmaz. Peygamber Efendimiz buyurdu ki: "Iman etmedikce 
cennete giremezsiniz, birbirinizi sevmedikce de iman etmis olmazsiniz."
"""
    sample_question = "Ask ve iman arasindaki iliski nedir?"
    
    strategies_to_test = [
        ("v1_baseline", "Baseline"),
        ("v3_few_shot", "Few-Shot"),
        ("v4_cot", "Chain-of-Thought"),
        ("v5_structured", "Structured Output"),
        ("v7_optimized", "Optimized")
    ]
    
    for version, name in strategies_to_test:
        print(f"\n--- {name} (version: {version}) ---")
        try:
            prompt, used_version = optimizer.build_prompt(
                task="rag_qa",
                version=version,
                context=sample_context,
                question=sample_question
            )
            # Show first 500 chars
            print(f"Prompt preview:\n{prompt[:500]}...")
            print(f"\n[Total length: {len(prompt)} chars]")
        except Exception as e:
            print(f"Error: {e}")


def test_structured_output_parsing():
    """Test structured output parsing."""
    print_section("STRUCTURED OUTPUT PARSING")
    
    # Sample LLM responses to parse
    test_responses = [
        # Clean JSON
        '{"tools": ["RAG", "EMAIL"], "search_query": "ask", "confidence": "yuksek"}',
        
        # JSON in text
        'Analiz sonucu:\n{"tools": ["CALENDAR"], "search_query": "", "calendar_date": "2024-01-20", "confidence": "orta"}',
        
        # JSON in code block
        '```json\n{"tools": ["RAG"], "search_query": "hutbe kurallari", "confidence": "yuksek"}\n```',
        
        # Malformed
        'EMAIL ve RAG gerekli'
    ]
    
    parser = StructuredOutputParser()
    
    for i, response in enumerate(test_responses, 1):
        print(f"\n[Test {i}]")
        print(f"Input: {response[:80]}...")
        
        parsed = parser.parse_json(response)
        print(f"Parsed: {json.dumps(parsed, ensure_ascii=False)}")
        
        if "tools" in parsed:
            validated = parser.validate_tool_detection(parsed)
            print(f"Valid: {validated['valid']}, Tools: {validated['tools']}")


def run_prompt_experiment(llm):
    """Run a controlled prompt experiment comparing versions."""
    print_section("CONTROLLED PROMPT EXPERIMENT")
    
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
    
    optimizer = PromptOptimizer(
        author_name=config.AUTHOR_NAME,
        experiments_dir=config.OUTPUT_DIR / "experiments"
    )
    
    # Test query
    test_query = "Ask nedir ve neden onemlidir?"
    print(f"\nTest Query: {test_query}")
    
    # Get context
    retrieval_result = retriever.retrieve_with_context(test_query, top_k=3)
    context = retrieval_result.get("context", "")
    
    if not context:
        print("[!] No context retrieved. Skipping experiment.")
        return
    
    print(f"Context length: {len(context)} chars")
    print(f"Sources: {len(retrieval_result.get('sources', []))}")
    
    # Versions to compare
    versions_to_test = ["v2_instructed", "v3_few_shot", "v4_cot", "v7_optimized"]
    
    results = []
    
    for version in versions_to_test:
        print(f"\n--- Testing: {version} ---")
        
        try:
            # Build prompt
            prompt, used_version = optimizer.build_prompt(
                task="rag_qa",
                version=version,
                context=context,
                question=test_query
            )
            
            print(f"Prompt length: {len(prompt)} chars")
            
            # Get response
            response = llm.invoke(prompt)
            
            # Analyze response
            has_citations = "[Kaynak" in response or "[kaynak" in response.lower()
            word_count = len(response.split())
            
            # Record experiment
            exp_id = optimizer.record_experiment(
                prompt_version=version,
                query=test_query,
                response=response,
                strategy=optimizer.get_prompt_version("rag_qa", version).strategy.value,
                metrics={
                    "response_length": len(response),
                    "word_count": word_count,
                    "has_citations": has_citations,
                    "prompt_length": len(prompt)
                }
            )
            
            print(f"Experiment ID: {exp_id}")
            print(f"Response length: {len(response)} chars, Words: {word_count}")
            print(f"Has citations: {has_citations}")
            print(f"\nResponse preview:\n{response[:400]}...")
            
            results.append({
                "version": version,
                "response_length": len(response),
                "word_count": word_count,
                "has_citations": has_citations
            })
            
        except Exception as e:
            print(f"Error: {e}")
    
    # Summary
    print_section("EXPERIMENT SUMMARY")
    print(f"\nQuery: {test_query}")
    print(f"\nResults:")
    print("-" * 50)
    print(f"{'Version':<20} {'Length':>8} {'Words':>8} {'Citations':>10}")
    print("-" * 50)
    
    for r in results:
        citations = "Yes" if r["has_citations"] else "No"
        print(f"{r['version']:<20} {r['response_length']:>8} {r['word_count']:>8} {citations:>10}")
    
    # Get experiment stats
    stats = optimizer.get_experiment_stats()
    print(f"\nTotal experiments recorded: {stats['total']}")


def run_strategy_comparison():
    """Compare different prompting strategies with multiple queries."""
    print_section("MULTI-QUERY STRATEGY COMPARISON")
    
    # Initialize LLM
    llm = OllamaLLM(
        model=config.OLLAMA_MODEL,
        base_url=config.OLLAMA_BASE_URL,
        temperature=0.3
    )
    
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
    
    optimizer = PromptOptimizer(author_name=config.AUTHOR_NAME)
    
    # Test queries
    test_queries = [
        "Namaz hakkinda ne soyluyor?",
        "Hutbede nasil davranmali?"
    ]
    
    results_summary = []
    
    for query in test_queries:
        print(f"\n[Query: {query}]")
        
        # Get context
        retrieval_result = retriever.retrieve_with_context(query, top_k=3)
        context = retrieval_result.get("context", "")
        
        if not context:
            print("  No context found, skipping...")
            continue
        
        # Compare v2_instructed vs v7_optimized
        for version in ["v2_instructed", "v7_optimized"]:
            prompt, _ = optimizer.build_prompt(
                task="rag_qa",
                version=version,
                context=context,
                question=query
            )
            
            response = llm.invoke(prompt)
            
            has_citations = "[Kaynak" in response
            
            results_summary.append({
                "query": query[:30],
                "version": version,
                "length": len(response),
                "citations": has_citations
            })
            
            print(f"  {version}: {len(response)} chars, citations={has_citations}")
    
    return results_summary


def main():
    print("="*60)
    print(" PROMPT OPTIMIZATION TEST SUITE")
    print("="*60)
    
    # Test 1: Show available prompt versions
    test_prompt_versions()
    
    # Test 2: Few-shot selection
    test_few_shot_selection()
    
    # Test 3: Prompt building
    test_prompt_building()
    
    # Test 4: Structured output parsing
    test_structured_output_parsing()
    
    # Test 5: Run experiment with LLM
    print_section("INITIALIZING LLM FOR EXPERIMENTS")
    try:
        llm = OllamaLLM(
            model=config.OLLAMA_MODEL,
            base_url=config.OLLAMA_BASE_URL,
            temperature=0.3  # Lower temperature for more consistent comparisons
        )
        print(f"LLM: {config.OLLAMA_MODEL}")
        
        # Run controlled experiment
        run_prompt_experiment(llm)
        
        # Run strategy comparison
        run_strategy_comparison()
        
    except Exception as e:
        print(f"[!] LLM Error: {e}")
        print("Make sure Ollama is running: ollama serve")
    
    print_section("TEST COMPLETE")


if __name__ == "__main__":
    main()
