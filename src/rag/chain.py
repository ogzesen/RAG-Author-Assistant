"""RAG chain for question answering with citations."""

from typing import Dict, Any, Optional, List
from langchain_ollama import OllamaLLM

from .retriever import RAGRetriever
from ..prompts.templates import PromptTemplates
from ..prompts.prompt_optimizer import PromptOptimizer, PromptStrategy


class RAGChain:
    """RAG chain combining retrieval with LLM generation."""
    
    def __init__(
        self,
        retriever: RAGRetriever,
        model_name: str = "llama3.1:8b",
        base_url: str = "http://localhost:11434",
        author_name: str = "Yazar",
        temperature: float = 0.7,
        prompt_version: str = "v7_optimized"
    ):
        """Initialize the RAG chain.
        
        Args:
            retriever: Retriever for document retrieval.
            model_name: Ollama model name.
            base_url: Ollama server URL.
            author_name: Name of the author for prompts.
            temperature: LLM temperature (0-1).
            prompt_version: Which prompt version to use (v1-v7).
        """
        self.retriever = retriever
        self.model_name = model_name
        self.base_url = base_url
        self.author_name = author_name
        self.prompt_version = prompt_version
        
        # Initialize LLM - lower temperature for factual accuracy
        self.llm = OllamaLLM(
            model=model_name,
            base_url=base_url,
            temperature=0.3  # Lower = more factual, less creative hallucination
        )
        
        # Initialize prompt templates (legacy)
        self.prompts = PromptTemplates(author_name=author_name)
        
        # Initialize prompt optimizer (new)
        self.optimizer = PromptOptimizer(author_name=author_name)
    
    def query(
        self,
        question: str,
        top_k: int = 5,
        include_sources: bool = True,
        use_chain_of_thought: bool = False,
        prompt_version: str = None
    ) -> Dict[str, Any]:
        """Answer a question using RAG.
        
        Args:
            question: User's question.
            top_k: Number of documents to retrieve.
            include_sources: Whether to include source citations.
            use_chain_of_thought: Whether to use CoT prompting for complex questions.
            prompt_version: Override default prompt version (v1_baseline to v7_optimized).
            
        Returns:
            Dictionary with answer and sources.
        """
        # Retrieve relevant context
        retrieval_result = self.retriever.retrieve_with_context(
            query=question,
            top_k=top_k
        )
        
        if not retrieval_result["has_results"]:
            return {
                "answer": "Uzgunum, bu konuda yazarin eserlerinde ilgili bir bilgi bulamadim. "
                         "Lutfen sorunuzu farkli kelimelerle sormayi deneyin.",
                "sources": [],
                "context_used": "",
                "retrieval_success": False
            }
        
        # Determine which prompt version to use
        version = prompt_version or self.prompt_version
        if use_chain_of_thought:
            version = "v4_cot"  # Force CoT version
        
        # Build prompt using optimizer
        try:
            prompt, used_version = self.optimizer.build_prompt(
                task="rag_qa",
                version=version,
                context=retrieval_result["context"],
                question=question,
                auto_few_shot=True
            )
        except Exception:
            # Fallback to legacy prompts if optimizer fails
            if use_chain_of_thought:
                prompt = self.prompts.get_chain_of_thought_prompt(
                    question=question,
                    context=retrieval_result["context"]
                )
            else:
                prompt = self.prompts.get_rag_prompt(
                    context=retrieval_result["context"],
                    question=question
                )
            used_version = "legacy"
        
        # Generate answer
        answer = self.llm.invoke(prompt)
        
        # Format answer with inline citations if sources are included
        if include_sources:
            answer = self._add_citation_footer(answer, retrieval_result["sources"])
        
        result = {
            "answer": answer,
            "context_used": retrieval_result["context"],
            "retrieval_success": True,
            "num_sources": retrieval_result.get("num_results", 0),
            "prompt_version": used_version
        }
        
        if include_sources:
            result["sources"] = retrieval_result["sources"]
        
        return result
    
    def _add_citation_footer(self, answer: str, sources: List[Dict[str, Any]]) -> str:
        """Add citation footer to answer.
        
        Args:
            answer: Generated answer.
            sources: List of source documents.
            
        Returns:
            Answer with citation footer.
        """
        if not sources:
            return answer
        
        # Build citation list
        citation_lines = ["\n\n[Kaynaklar]"]
        for src in sources[:3]:  # Show top 3 sources
            source_name = src.get("source", "Bilinmeyen")
            score = src.get("score", 0)
            citation_lines.append(f"  [{src['index']}] {source_name} (guven: {score:.2f})")
        
        return answer + "\n".join(citation_lines)
    
    def summarize(self, question: str, top_k: int = 7) -> Dict[str, Any]:
        """Generate a summary based on retrieved content.
        
        Args:
            question: Topic or question to summarize.
            top_k: Number of documents to use (more for summaries).
            
        Returns:
            Dictionary with summary and sources.
        """
        # Retrieve relevant context - use more chunks for summaries
        retrieval_result = self.retriever.retrieve_with_context(
            query=question,
            top_k=top_k
        )
        
        if not retrieval_result["has_results"]:
            return {
                "summary": "Bu konu hakkında yazarın eserlerinde yeterli bilgi bulunamadı.",
                "sources": [],
                "success": False
            }
        
        # Build summary prompt
        prompt = self.prompts.get_summary_prompt(
            context=retrieval_result["context"],
            topic=question
        )
        
        # Generate summary
        summary = self.llm.invoke(prompt)
        
        # Add source attribution
        source_names = list(set(
            src.get("source", "Bilinmeyen") 
            for src in retrieval_result["sources"]
        ))
        summary += f"\n\n[Bu ozet su kaynaklardan derlenmistir: {', '.join(source_names[:3])}]"
        
        return {
            "summary": summary,
            "sources": retrieval_result["sources"],
            "success": True
        }
    
    def query_with_verification(
        self,
        question: str,
        top_k: int = 5
    ) -> Dict[str, Any]:
        """Query with self-verification for factual grounding.
        
        This method asks the LLM to verify its answer against the sources.
        
        Args:
            question: User's question.
            top_k: Number of documents to retrieve.
            
        Returns:
            Dictionary with verified answer and confidence.
        """
        # First, get the basic answer
        result = self.query(question, top_k=top_k, include_sources=True)
        
        if not result.get("retrieval_success"):
            return result
        
        # Verify the answer
        verification_prompt = f"""Aşağıdaki yanıtın verilen bağlamla tutarlılığını kontrol et.

BAĞLAM:
{result['context_used'][:2000]}

SORU: {question}

YANIT: {result['answer'][:1000]}

Bu yanıt bağlamla tutarlı mı? Yanıt:
1. "DOĞRU" - Yanıt bağlamla tutarlı
2. "KISMI" - Yanıt kısmen bağlamla tutarlı  
3. "YANLIŞ" - Yanıt bağlamla tutarsız

Değerlendirme (tek kelime):"""

        verification = self.llm.invoke(verification_prompt)
        
        # Parse verification result
        verification_lower = verification.lower().strip()
        if "doğru" in verification_lower:
            confidence = "high"
        elif "kısmi" in verification_lower:
            confidence = "medium"
        else:
            confidence = "low"
        
        result["verification"] = verification
        result["confidence"] = confidence
        
        return result
    
    def analyze_for_tools(self, user_input: str) -> Dict[str, Any]:
        """Analyze user input to determine if tools are needed.
        
        Args:
            user_input: User's input message.
            
        Returns:
            Dictionary with tool analysis results.
        """
        prompt = self.prompts.get_tool_detection_prompt(user_input)
        
        response = self.llm.invoke(prompt)
        
        # Parse the response for tool indicators
        response_lower = response.lower()
        
        tools_needed = []
        if any(word in response_lower for word in ["email", "mail", "e-posta", "gönder"]):
            tools_needed.append("email")
        if any(word in response_lower for word in ["calendar", "takvim", "planla", "hatırlat", "etkinlik"]):
            tools_needed.append("calendar")
        
        return {
            "raw_response": response,
            "tools_needed": tools_needed,
            "needs_rag": "rag" in response_lower or "ara" in response_lower or not tools_needed
        }
