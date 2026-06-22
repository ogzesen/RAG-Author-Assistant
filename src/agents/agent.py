"""Main agent orchestrating RAG and tool usage."""

import json
from typing import Dict, Any, List, Optional

from ..rag.chain import RAGChain
from ..prompts.templates import PromptTemplates
from .tools import EmailTool, CalendarTool


class TurkishAuthorAgent:
    """Agent that orchestrates RAG queries and tool usage."""
    
    def __init__(
        self,
        rag_chain: RAGChain,
        email_tool: EmailTool = None,
        calendar_tool: CalendarTool = None,
        author_name: str = "Yazar"
    ):
        """Initialize the agent.
        
        Args:
            rag_chain: RAG chain for document queries.
            email_tool: Email tool instance.
            calendar_tool: Calendar tool instance.
            author_name: Name of the author.
        """
        self.rag_chain = rag_chain
        self.email_tool = email_tool or EmailTool()
        self.calendar_tool = calendar_tool or CalendarTool()
        self.author_name = author_name
        self.prompts = PromptTemplates(author_name=author_name)
        
        # Conversation history for context
        self.conversation_history: List[Dict[str, str]] = []
        
    def process(self, user_input: str) -> Dict[str, Any]:
        """Process user input and return response.
        
        Args:
            user_input: User's input message.
            
        Returns:
            Dictionary with response and any tool outputs.
        """
        # Add to conversation history
        self.conversation_history.append({
            "role": "user",
            "content": user_input
        })
        
        # Detect required tools
        tools_analysis = self._detect_tools(user_input)
        tools_needed = tools_analysis.get("tools_needed", [])
        
        result = {
            "user_input": user_input,
            "tools_used": [],
            "rag_response": None,
            "tool_outputs": [],
            "final_response": ""
        }
        
        # Step 1: RAG query if needed
        rag_response = None
        if tools_analysis.get("needs_rag", True) or not tools_needed:
            rag_response = self.rag_chain.query(user_input)
            result["rag_response"] = rag_response
            result["tools_used"].append("RAG")
        
        # Step 2: Process email tool if needed
        if "email" in tools_needed:
            email_result = self._handle_email(user_input, rag_response)
            result["tool_outputs"].append({
                "tool": "EMAIL",
                "result": email_result
            })
            result["tools_used"].append("EMAIL")
        
        # Step 3: Process calendar tool if needed
        if "calendar" in tools_needed:
            calendar_result = self._handle_calendar(user_input, rag_response)
            result["tool_outputs"].append({
                "tool": "CALENDAR",
                "result": calendar_result
            })
            result["tools_used"].append("CALENDAR")
        
        # Step 4: Compose final response
        result["final_response"] = self._compose_response(result)
        
        # Add to conversation history
        self.conversation_history.append({
            "role": "assistant",
            "content": result["final_response"]
        })
        
        # Self-check: Verify operations completed successfully
        result["self_check"] = self._self_check(result)
        
        return result
    
    def _detect_tools(self, user_input: str) -> Dict[str, Any]:
        """Detect which tools are needed for the user input.
        
        Args:
            user_input: User's input message.
            
        Returns:
            Dictionary with tool detection results.
        """
        user_lower = user_input.lower()
        
        tools_needed = []
        
        # Email detection keywords
        email_keywords = [
            "mail", "e-posta", "eposta", "gönder", "paylaş", 
            "ilet", "email", "yolla"
        ]
        if any(kw in user_lower for kw in email_keywords):
            tools_needed.append("email")
        
        # Calendar detection keywords
        calendar_keywords = [
            "takvim", "planla", "hatırlat", "hatırlatıcı", "etkinlik",
            "calendar", "randevu", "seans", "plan", "programla"
        ]
        if any(kw in user_lower for kw in calendar_keywords):
            tools_needed.append("calendar")
        
        # Determine if RAG is needed
        needs_rag = True
        if tools_needed and not any(
            kw in user_lower for kw in ["özet", "anlat", "ne", "nasıl", "nedir", "hakkında"]
        ):
            # If only calendar scheduling without content query
            if tools_needed == ["calendar"] and "okuma" in user_lower:
                needs_rag = False
        
        return {
            "tools_needed": tools_needed,
            "needs_rag": needs_rag
        }
    
    def _handle_email(
        self, 
        user_input: str, 
        rag_response: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Handle email tool execution.
        
        Args:
            user_input: Original user input.
            rag_response: RAG response if available.
            
        Returns:
            Email tool result.
        """
        # Get content for email
        if rag_response and rag_response.get("answer"):
            content = rag_response["answer"]
            sources = rag_response.get("sources", [])
        else:
            # Generate a summary for the email
            summary_result = self.rag_chain.summarize(user_input)
            content = summary_result.get("summary", "")
            sources = summary_result.get("sources", [])
        
        # Extract topic from user input
        topic = self._extract_topic(user_input)
        
        # Format email
        email_content = self.email_tool.format_summary_email(
            summary=content,
            topic=topic,
            sources=sources,
            author_name=self.author_name
        )
        
        # Send/simulate email
        # Default to a placeholder email for simulation
        to_address = "okuyucu@example.com"
        
        result = self.email_tool.send_email(
            to_address=to_address,
            subject=email_content["subject"],
            body=email_content["body"]
        )
        
        return result
    
    def _handle_calendar(
        self, 
        user_input: str,
        rag_response: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Handle calendar tool execution.
        
        Args:
            user_input: Original user input.
            rag_response: RAG response if available.
            
        Returns:
            Calendar tool result.
        """
        # Try to parse event details from LLM
        context = ""
        if rag_response and rag_response.get("context_used"):
            context = rag_response["context_used"][:500]
        
        prompt = self.prompts.get_calendar_event_prompt(user_input, context)
        
        try:
            # Get event details from LLM
            event_json = self.rag_chain.llm.invoke(prompt)
            parsed = self.calendar_tool.parse_event_from_json(event_json)
            
            if parsed["success"]:
                event_data = parsed["data"]
                result = self.calendar_tool.create_event(
                    title=event_data.get("title", "Okuma Seansı"),
                    description=event_data.get("description", ""),
                    date=event_data.get("date"),
                    time=event_data.get("time", "10:00"),
                    duration_hours=event_data.get("duration_hours", 1)
                )
            else:
                # Fallback to default reading session
                topic = self._extract_topic(user_input)
                result = self.calendar_tool.create_reading_session(
                    topic=topic,
                    author_name=self.author_name
                )
        except Exception as e:
            # Fallback to default
            result = self.calendar_tool.create_reading_session(
                author_name=self.author_name
            )
            result["parse_error"] = str(e)
        
        return result
    
    def _extract_topic(self, user_input: str) -> str:
        """Extract topic from user input.
        
        Args:
            user_input: User's input message.
            
        Returns:
            Extracted topic string.
        """
        # Simple topic extraction - could be enhanced with NLP
        topic_markers = ["hakkında", "konusunda", "ile ilgili", "üzerine"]
        
        user_lower = user_input.lower()
        for marker in topic_markers:
            if marker in user_lower:
                # Get text before the marker
                idx = user_lower.find(marker)
                topic = user_input[:idx].strip()
                # Clean up common prefixes
                for prefix in ["yazarın", "yazar", "kitabın", "kitap"]:
                    if topic.lower().startswith(prefix):
                        topic = topic[len(prefix):].strip()
                if topic:
                    return topic
        
        # Fallback: return first few words
        words = user_input.split()[:5]
        return " ".join(words)
    
    def _compose_response(self, result: Dict[str, Any]) -> str:
        """Compose the final response from all components.
        
        Args:
            result: Result dictionary with all outputs.
            
        Returns:
            Composed response string.
        """
        parts = []
        
        # Add RAG response
        if result["rag_response"] and result["rag_response"].get("answer"):
            parts.append(result["rag_response"]["answer"])
            
            # Add source citations if available
            sources = result["rag_response"].get("sources", [])
            if sources:
                source_names = [s.get("source", "") for s in sources[:3]]
                parts.append(f"\n📚 Kaynaklar: {', '.join(source_names)}")
        
        # Add tool outputs
        for tool_output in result["tool_outputs"]:
            tool_name = tool_output["tool"]
            tool_result = tool_output["result"]
            
            if tool_name == "EMAIL":
                if tool_result.get("success"):
                    parts.append(f"\n✉️ {tool_result.get('message', 'E-posta gönderildi')}")
                else:
                    parts.append(f"\n❌ E-posta hatası: {tool_result.get('message', 'Bilinmeyen hata')}")
            
            elif tool_name == "CALENDAR":
                if tool_result.get("success"):
                    event = tool_result.get("event", {})
                    parts.append(
                        f"\n📅 Takvim etkinliği oluşturuldu: {event.get('title', 'Etkinlik')}"
                        f"\n   Başlangıç: {event.get('start', 'Belirtilmemiş')}"
                    )
                else:
                    parts.append(f"\n❌ Takvim hatası: {tool_result.get('message', 'Bilinmeyen hata')}")
        
        return "\n".join(parts) if parts else "Üzgünüm, bu talebi işleyemedim."
    
    def _self_check(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """Perform self-check on the operation results.
        
        Args:
            result: Result dictionary to check.
            
        Returns:
            Self-check results.
        """
        checks = {
            "all_tools_succeeded": True,
            "has_response": bool(result.get("final_response")),
            "issues": []
        }
        
        # Check tool outputs
        for tool_output in result.get("tool_outputs", []):
            tool_result = tool_output.get("result", {})
            if not tool_result.get("success", False):
                checks["all_tools_succeeded"] = False
                checks["issues"].append(
                    f"{tool_output['tool']}: {tool_result.get('error', 'Başarısız')}"
                )
        
        # Check RAG response
        if result.get("rag_response"):
            if not result["rag_response"].get("answer"):
                checks["issues"].append("RAG yanıtı boş")
        
        checks["passed"] = checks["all_tools_succeeded"] and checks["has_response"]
        
        return checks
    
    def get_conversation_history(self) -> List[Dict[str, str]]:
        """Get the conversation history.
        
        Returns:
            List of conversation messages.
        """
        return self.conversation_history
    
    def clear_history(self) -> None:
        """Clear the conversation history."""
        self.conversation_history = []
