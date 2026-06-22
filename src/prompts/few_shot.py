"""Few-shot examples for improved Turkish responses."""

from typing import List, Dict, Any


class FewShotExamples:
    """Manage few-shot examples for different tasks."""
    
    def __init__(self, author_name: str = "Yazar"):
        """Initialize few-shot examples.
        
        Args:
            author_name: Name of the author for context.
        """
        self.author_name = author_name
    
    def get_qa_examples(self) -> str:
        """Get question-answering few-shot examples.
        
        Returns:
            Formatted few-shot examples string.
        """
        examples = [
            {
                "question": "Yazar aşk hakkında ne düşünüyor?",
                "context": "[Kaynak 1: Roman A]\nAşk, insanın en derin duygusudur. Onsuz hayat anlamsızlaşır.",
                "answer": "Yazara göre aşk, insanın en temel ve derin duygularından biridir. [Kaynak 1]'de belirttiği gibi, aşk olmadan hayatın anlam kazanması zorlaşır. Yazar, aşkı varoluşsal bir gereklilik olarak görüyor."
            },
            {
                "question": "Yazarın doğa tasvirleri nasıldır?",
                "context": "[Kaynak 1: Hikaye B]\nDağların ardından süzülen ışık, vadiye altın rengi seriyordu. Yapraklar rüzgarla dans ediyordu.",
                "answer": "Yazarın doğa tasvirleri oldukça şiirsel ve görsel bir dil kullanır. [Kaynak 1]'de görüldüğü gibi, ışık ve hareket unsurlarını ustaca bir araya getirir. 'Altın rengi' ve 'dans' gibi metaforlarla doğayı canlandırır."
            },
            {
                "question": "Kitapta İstanbul nasıl anlatılıyor?",
                "context": "[Kaynak 1: Roman C]\nİstanbul, iki kıtanın buluştuğu yer. Boğaz'ın mavisi, tarihin her köşesinde hissedilir.",
                "answer": "Yazar, İstanbul'u coğrafi ve tarihi zenginliğiyle ele alır. [Kaynak 1]'de İstanbul'un iki kıta arasındaki konumu ve Boğaz'ın güzelliği vurgulanır. Şehir, tarihin izlerini taşıyan canlı bir mekan olarak betimlenir."
            }
        ]
        
        formatted = []
        for ex in examples:
            formatted.append(f"""Soru: {ex['question']}
Bağlam: {ex['context']}
Yanıt: {ex['answer']}""")
        
        return "\n\n---\n\n".join(formatted)
    
    def get_summary_examples(self) -> str:
        """Get summarization few-shot examples.
        
        Returns:
            Formatted few-shot examples string.
        """
        return """Örnek Özet:

Konu: Yazarın aşk anlayışı

Özet:
Yazarın eserlerinde aşk, varoluşun temel taşlarından biri olarak karşımıza çıkar. 
Karakterleri genellikle aşk aracılığıyla dönüşüm yaşar ve kendilerini keşfeder.
Yazar, aşkı sadece romantik bir duygu olarak değil, hayata anlam katan evrensel 
bir güç olarak ele alır. [Kaynak 1, 2, 3]"""

    def get_tool_examples(self) -> List[Dict[str, Any]]:
        """Get tool usage few-shot examples.
        
        Returns:
            List of tool usage examples.
        """
        return [
            {
                "input": "Yazarın aşk hakkındaki görüşlerini özetle ve bana mail at",
                "tools": ["RAG", "EMAIL"],
                "explanation": "Önce RAG ile aşk konusunda arama yapılır, sonra özet e-posta olarak gönderilir"
            },
            {
                "input": "Yarın için bir okuma seansı planla",
                "tools": ["CALENDAR"],
                "explanation": "Takvime okuma etkinliği eklenir"
            },
            {
                "input": "Yazar İstanbul'u nasıl anlatıyor?",
                "tools": ["RAG"],
                "explanation": "Sadece RAG araması yapılır, araç kullanımı gerekmez"
            },
            {
                "input": "Haftalık özet hazırla, mail at ve gelecek hafta için hatırlatıcı koy",
                "tools": ["RAG", "EMAIL", "CALENDAR"],
                "explanation": "Tüm araçlar sırayla kullanılır"
            }
        ]
    
    def get_email_examples(self) -> str:
        """Get email formatting few-shot examples.
        
        Returns:
            Formatted email example string.
        """
        return f"""Örnek E-posta:

Konu: {self.author_name} - Aşk Teması Özeti

Sayın Okuyucu,

{self.author_name}'ın eserlerindeki aşk teması hakkında hazırladığım özeti 
sizinle paylaşmak istiyorum.

Yazarın aşk anlayışı, eserlerinin temel taşlarından birini oluşturur. 
Karakterleri aşk aracılığıyla dönüşüm yaşar ve kendilerini keşfeder.

Saygılarımla,
{self.author_name} Eserleri Asistanı"""

    def get_calendar_examples(self) -> str:
        """Get calendar event few-shot examples.
        
        Returns:
            Formatted calendar example string.
        """
        return """Örnek Takvim Etkinliği:

Kullanıcı: "Yarın saat 3'te okuma seansı planla"

JSON Çıktısı:
{
    "title": "Okuma Seansı",
    "description": "Yazarın eserleri okuma ve inceleme zamanı",
    "date": "2024-01-15",
    "time": "15:00",
    "duration_hours": 1
}"""

    def format_for_prompt(self, examples: List[Dict[str, Any]], template: str) -> str:
        """Format examples for inclusion in a prompt.
        
        Args:
            examples: List of example dictionaries.
            template: Template string with placeholders.
            
        Returns:
            Formatted examples string.
        """
        formatted = []
        for ex in examples:
            formatted.append(template.format(**ex))
        return "\n\n".join(formatted)
