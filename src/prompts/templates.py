"""Prompt templates for Turkish Author RAG Agent."""

from typing import Optional
from .few_shot import FewShotExamples


class PromptTemplates:
    """Manage prompt templates for different tasks."""
    
    def __init__(self, author_name: str = "Yazar"):
        """Initialize prompt templates.
        
        Args:
            author_name: Name of the author for context.
        """
        self.author_name = author_name
        self.few_shot = FewShotExamples(author_name=author_name)
    
    def get_rag_prompt(
        self, 
        context: str, 
        question: str,
        use_few_shot: bool = True
    ) -> str:
        """Get the RAG question-answering prompt.
        
        Args:
            context: Retrieved context from documents.
            question: User's question.
            use_few_shot: Whether to include few-shot examples.
            
        Returns:
            Formatted prompt string.
        """
        few_shot_section = ""
        if use_few_shot:
            examples = self.few_shot.get_qa_examples()
            if examples:
                few_shot_section = f"\n\nÖrnek Soru-Cevaplar:\n{examples}\n"
        
        return f"""Sen {self.author_name} eserlerinde uzmanlaşmış bir edebiyat asistanısın.
Görevin, verilen bağlamı kullanarak kullanıcının sorularını doğru ve kapsamlı şekilde yanıtlamak.

Kurallar:
1. SADECE verilen bağlamdaki bilgileri kullan
2. Bağlamda olmayan bilgileri uydurma
3. Yanıtlarında kaynak numaralarını belirt (örn: [Kaynak 1])
4. Eğer bağlamda yeterli bilgi yoksa, bunu açıkça belirt
5. Türkçe yanıt ver
6. ÖNEMLİ: Türkçe kelimeleri bağlamdan AYNEN kopyala, yazımını değiştirme
   Özellikle dini/tasavvufi terimler: ahiret, cennet, cehennem, tasavvuf, muhabbet, tevhid, vs.
{few_shot_section}
--- BAĞLAM BAŞLANGICI ---
{context}
--- BAĞLAM SONU ---

Soru: {question}

Yanıt:"""
    
    def get_summary_prompt(self, context: str, topic: str) -> str:
        """Get the summarization prompt.
        
        Args:
            context: Retrieved context from documents.
            topic: Topic to summarize.
            
        Returns:
            Formatted prompt string.
        """
        return f"""Sen {self.author_name} eserlerini özetleme konusunda uzman bir asistansın.

Görevin, verilen bağlamı kullanarak "{topic}" konusunda kapsamlı bir özet hazırlamak.

Özet Kuralları:
1. Özet Türkçe olmalı
2. Ana fikirleri ve önemli noktaları vurgula
3. Yazarın bakış açısını yansıt
4. Kaynaklara referans ver
5. 3-5 paragraf uzunluğunda olmalı
6. Türkçe kelimeleri bağlamdan AYNEN kopyala (ahiret, cennet, tasavvuf vs.)

--- BAĞLAM ---
{context}
--- BAĞLAM SONU ---

Konu: {topic}

Özet:"""
    
    def get_tool_detection_prompt(self, user_input: str) -> str:
        """Get the tool detection prompt.
        
        Args:
            user_input: User's input message.
            
        Returns:
            Formatted prompt string.
        """
        return f"""Kullanıcının mesajını analiz et ve hangi araçların gerekli olduğunu belirle.

Mevcut Araçlar:
1. EMAIL - E-posta göndermek için (özetleri mail at, gönder, paylaş gibi ifadeler)
2. CALENDAR - Takvim etkinliği oluşturmak için (planla, hatırlat, takvime ekle gibi ifadeler)
3. RAG - Yazarın eserlerinde arama yapmak için (herhangi bir soru veya bilgi talebi)

Kullanıcı Mesajı: "{user_input}"

Hangi araçlar gerekli? Kısa cevap ver (EMAIL, CALENDAR, RAG veya kombinasyonları):"""

    def get_email_content_prompt(
        self, 
        summary: str, 
        topic: str,
        recipient_name: str = "Değerli Okuyucu"
    ) -> str:
        """Get the email content generation prompt.
        
        Args:
            summary: Summary content to include.
            topic: Topic of the summary.
            recipient_name: Name of the recipient.
            
        Returns:
            Formatted prompt string.
        """
        return f"""Aşağıdaki özeti profesyonel bir e-posta formatına dönüştür.

Özet Konusu: {topic}
Özet İçeriği:
{summary}

E-posta Formatı:
- Konu satırı ile başla
- Resmi ama samimi bir selamlama
- Özetin düzenlenmiş hali
- Kapanış ve imza

Alıcı: {recipient_name}
Gönderen: {self.author_name} Eserleri Asistanı

E-posta:"""

    def get_calendar_event_prompt(self, user_input: str, context: str = "") -> str:
        """Get the calendar event extraction prompt.
        
        Args:
            user_input: User's input about the event.
            context: Optional context from documents.
            
        Returns:
            Formatted prompt string.
        """
        return f"""Kullanıcının talebinden takvim etkinliği bilgilerini çıkar.

Kullanıcı Talebi: "{user_input}"

{f'İlgili Bağlam: {context}' if context else ''}

Aşağıdaki formatta JSON çıktısı ver:
{{
    "title": "Etkinlik başlığı",
    "description": "Etkinlik açıklaması",
    "date": "YYYY-MM-DD formatında tarih (belirtilmemişse yarının tarihi)",
    "time": "HH:MM formatında saat (belirtilmemişse 10:00)",
    "duration_hours": sayı olarak süre (belirtilmemişse 1)
}}

JSON:"""

    def get_chain_of_thought_prompt(self, question: str, context: str) -> str:
        """Get a chain-of-thought reasoning prompt.
        
        Args:
            question: User's question.
            context: Retrieved context.
            
        Returns:
            Formatted prompt string.
        """
        return f"""Sen {self.author_name} eserlerinde uzmanlaşmış bir edebiyat asistanısın.
Soruyu adım adım düşünerek yanıtla.
ÖNEMLİ: Türkçe kelimeleri bağlamdan AYNEN kopyala, yazımını değiştirme.

--- BAĞLAM ---
{context}
--- BAĞLAM SONU ---

Soru: {question}

Adım adım düşünelim:

1. Önce sorunun ne sorduğunu anlayalım:
   [Soruyu kendi cümlelerinle ifade et]

2. Bağlamda bu konuyla ilgili bilgileri bulalım:
   [İlgili bilgileri listele]

3. Bu bilgilerden çıkarımlar yapalım:
   [Çıkarımlarını yaz]

4. Sonuç olarak:
   [Final yanıtını ver]

Yanıt:"""

    def get_structured_tool_prompt(self, user_input: str) -> str:
        """Get structured output prompt for tool detection.
        
        Args:
            user_input: User's input message.
            
        Returns:
            Formatted prompt for JSON output.
        """
        return f"""Kullanıcının mesajını analiz et ve aşağıdaki JSON formatında yanıt ver.

Kullanıcı Mesajı: "{user_input}"

Analiz kuralları:
- "needs_search": Yazarın eserleri hakkında bilgi aranması gerekiyorsa true
- "needs_email": E-posta gönderilmesi isteniyorsa true (mail, gönder, paylaş kelimeleri)
- "needs_calendar": Takvim etkinliği isteniyorsa true (planla, hatırlat, takvim kelimeleri)
- "search_query": Arama yapılacaksa, aranacak konu
- "email_topic": E-posta konusu
- "calendar_details": Takvim etkinliği detayları

JSON formatında yanıt ver:
{{
    "needs_search": true/false,
    "needs_email": true/false,
    "needs_calendar": true/false,
    "search_query": "aranacak konu veya boş string",
    "email_topic": "e-posta konusu veya boş string",
    "calendar_details": "takvim detayları veya boş string"
}}

JSON:"""

    def get_grounding_check_prompt(self, answer: str, context: str) -> str:
        """Get prompt to verify answer is grounded in context.
        
        Args:
            answer: Generated answer to verify.
            context: Source context.
            
        Returns:
            Formatted verification prompt.
        """
        return f"""Aşağıdaki yanıtın verilen bağlama dayalı olup olmadığını kontrol et.

BAĞLAM:
{context[:3000]}

YANIT:
{answer}

Değerlendirme kriterleri:
1. Yanıttaki her iddia bağlamda destekleniyor mu?
2. Bağlamda olmayan bilgiler uydurulmuş mu?
3. Kaynaklar doğru referans edilmiş mi?

JSON formatında değerlendir:
{{
    "is_grounded": true/false,
    "confidence": "high/medium/low",
    "issues": ["varsa sorunlar listesi"],
    "suggested_correction": "düzeltme önerisi veya null"
}}

JSON:"""

    def get_query_reformulation_prompt(self, original_query: str) -> str:
        """Get prompt to reformulate a query for better retrieval.
        
        Args:
            original_query: Original user query.
            
        Returns:
            Formatted prompt for query reformulation.
        """
        return f"""Aşağıdaki soruyu daha iyi arama sonuçları için yeniden formüle et.

Orijinal Soru: "{original_query}"

3 farklı arama sorgusu oluştur:
1. Orijinalin daha spesifik hali
2. Anahtar kelimeler odaklı
3. Eş anlamlı kelimelerle

JSON formatında:
{{
    "queries": [
        "sorgu 1",
        "sorgu 2", 
        "sorgu 3"
    ]
}}

JSON:"""

    def get_answer_with_citations_prompt(
        self, 
        context: str, 
        question: str,
        citation_style: str = "inline"
    ) -> str:
        """Get prompt for answer with specific citation style.
        
        Args:
            context: Retrieved context.
            question: User's question.
            citation_style: "inline" or "footnote".
            
        Returns:
            Formatted prompt.
        """
        citation_instructions = ""
        if citation_style == "inline":
            citation_instructions = """
Alıntı Kuralları (Satır İçi):
- Her iddiadan sonra [Kaynak X] formatında kaynak belirt
- Örnek: "Yazar, aşkı hayatın anlamı olarak görür [Kaynak 1]."
"""
        else:
            citation_instructions = """
Alıntı Kuralları (Dipnot):
- Yanıtın sonunda kaynakları listele
- Metin içinde numaralarla referans ver (1), (2) şeklinde
"""

        return f"""Sen {self.author_name} eserlerinde uzmanlaşmış akademik bir asistansın.
Soruyu bağlama dayanarak yanıtla ve kaynaklarını belirt.
ÖNEMLİ: Türkçe kelimeleri bağlamdan AYNEN kopyala, yazımını değiştirme.
{citation_instructions}

--- BAĞLAM ---
{context}
--- BAĞLAM SONU ---

Soru: {question}

Yanıt (kaynaklarla birlikte):"""
