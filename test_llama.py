#!/usr/bin/env python3
"""
Simple script to test Llama 3.1 connection via Ollama.

Prerequisites:
1. Install Ollama: https://ollama.com/
2. Run: ollama pull llama3.1:8b
3. Start Ollama: ollama serveHello

4. Install: pip install langchain-ollama

Usage:
    python test_llama.py
"""

from langchain_ollama import OllamaLLM


def main():
    # Initialize the LLM
    print("Connecting to Ollama...")
    llm = OllamaLLM(
        model="llama3.1:8b",
        base_url="http://localhost:11434",
        temperature=0.7
    )
    
    print("Connected! You can now chat with Llama 3.1")
    print("Type 'quit' to exit.\n")
    
    while True:
        # Get user input
        user_input = input("You: ").strip()
        
        if not user_input:
            continue
            
        if user_input.lower() in ["quit", "exit", "q"]:
            print("Goodbye!")
            break
        
        # Get response from LLM
        print("\nLlama 3.1: ", end="", flush=True)
        try:
            response = llm.invoke(user_input)
            print(response)
        except Exception as e:
            print(f"\nError: {e}")
            print("Make sure Ollama is running: ollama serve")
        
        print()


if __name__ == "__main__":
    main()
