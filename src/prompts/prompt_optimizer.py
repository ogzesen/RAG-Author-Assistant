"""
Systematic Prompt Engineering & Optimization Framework.

This module provides:
1. Prompt Templates Library - Versioned templates with different strategies
2. Few-Shot Selection - Dynamic example selection based on query similarity
3. Prompt Search/Experiments - A/B testing framework
4. Structured Outputs - JSON schema enforcement
5. Prompt Evaluation - Quality metrics tracking
"""

import json
import hashlib
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from enum import Enum
from pathlib import Path


class PromptStrategy(Enum):
    """Different prompting strategies."""
    BASELINE = "baseline"           # Simple, direct prompt
    FEW_SHOT = "few_shot"           # With examples
    CHAIN_OF_THOUGHT = "cot"        # Step-by-step reasoning
    STRUCTURED = "structured"        # JSON output format
    ROLE_BASED = "role_based"       # Strong persona/role
    TEMPLATE_FILLING = "template"   # Fill-in-the-blank style


@dataclass
class PromptVersion:
    """A versioned prompt with metadata."""
    version: str
    strategy: PromptStrategy
    template: str
    description: str
    created_at: str = None
    
    def __post_init__(self):
        if self.created_at is None:
            self.created_at = datetime.now().isoformat()


@dataclass
class PromptExperiment:
    """Record of a prompt experiment."""
    experiment_id: str
    prompt_version: str
    query: str
    response: str
    strategy: str
    metrics: Dict[str, Any]
    timestamp: str = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now().isoformat()


class PromptOptimizer:
    """Systematic prompt optimization with experiments and tracking."""
    
    def __init__(
        self, 
        author_name: str = "Yazar",
        experiments_dir: Optional[Path] = None
    ):
        """Initialize the prompt optimizer.
        
        Args:
            author_name: Name of the author for prompts.
            experiments_dir: Directory to save experiment results.
        """
        self.author_name = author_name
        self.experiments_dir = experiments_dir
        self._experiments: List[PromptExperiment] = []
        self._prompt_versions = self._initialize_prompt_versions()
        self._few_shot_bank = self._initialize_few_shot_bank()
    
    def _initialize_prompt_versions(self) -> Dict[str, Dict[str, PromptVersion]]:
        """Initialize the prompt version library."""
        return {
            "rag_qa": {
                "v1_baseline": PromptVersion(
                    version="v1_baseline",
                    strategy=PromptStrategy.BASELINE,
                    template="""Baglamda verilen bilgileri kullanarak soruyu yanitla.

Baglam:
{context}

Soru: {question}

Yanit:""",
                    description="Simple baseline prompt without instructions"
                ),
                
                "v2_instructed": PromptVersion(
                    version="v2_instructed",
                    strategy=PromptStrategy.BASELINE,
                    template="""Sen {author_name} eserlerinde uzmanlasmis bir asistansin.
Gorev: Verilen baglamdaki bilgileri kullanarak soruyu yanitla.

Kurallar:
- SADECE baglamdaki bilgileri kullan - UYDURMA!
- Baglamda olmayan bilgileri EKLEME
- Turkce yanit ver
- Turkce kelimeleri baglamdan AYNEN kopyala

--- BAGLAM ---
{context}
--- BAGLAM SONU ---

Soru: {question}

Yanit (SADECE baglamdaki bilgilerle):""",
                    description="Baseline with clear instructions"
                ),
                
                "v3_few_shot": PromptVersion(
                    version="v3_few_shot",
                    strategy=PromptStrategy.FEW_SHOT,
                    template="""Sen {author_name} eserlerinde uzmanlasmis bir edebiyat asistanisin.

Ornek Soru-Cevaplar:
{few_shot_examples}

Simdi asagidaki soruyu ayni formatta yanitla.

--- BAGLAM ---
{context}
--- BAGLAM SONU ---

Soru: {question}

Yanit:""",
                    description="Few-shot prompt with examples"
                ),
                
                "v4_cot": PromptVersion(
                    version="v4_cot",
                    strategy=PromptStrategy.CHAIN_OF_THOUGHT,
                    template="""Sen {author_name} eserlerinde uzmanlasmis bir edebiyat asistanisin.
Soruyu adim adim dusünerek yanitla.

--- BAGLAM ---
{context}
--- BAGLAM SONU ---

Soru: {question}

Adim adim düsünelim:

1. Sorunun ne sordugunu anlayalim:
   [Soruyu kendi cümlelerinle ifade et]

2. Baglamda ilgili bilgileri bulalim:
   [Ilgili bilgileri listele ve kaynak numaralarini belirt]

3. Bu bilgilerden cikarimlar yapalim:
   [Cikarimlarini yaz]

4. Sonuc olarak:
   [Final yanitini ver - kaynaklara referans vererek]""",
                    description="Chain-of-thought reasoning prompt"
                ),
                
                "v5_structured": PromptVersion(
                    version="v5_structured",
                    strategy=PromptStrategy.STRUCTURED,
                    template="""Sen {author_name} eserlerinde uzmanlasmis bir asistansin.

--- BAGLAM ---
{context}
--- BAGLAM SONU ---

Soru: {question}

Asagidaki JSON formatinda yanit ver:
{{
    "anlama": "Soruyu nasil anladigin (1 cumle)",
    "ilgili_bilgiler": ["Baglamdan bulunan ilgili bilgiler listesi"],
    "kaynaklar": ["Kullanilan kaynak numaralari"],
    "yanit": "Sorunun detayli yaniti",
    "guven_seviyesi": "yuksek/orta/dusuk"
}}

JSON:""",
                    description="Structured JSON output prompt"
                ),
                
                "v6_role_expert": PromptVersion(
                    version="v6_role_expert",
                    strategy=PromptStrategy.ROLE_BASED,
                    template="""Sen 20 yildir {author_name} eserleri üzerinde calisan, 
doktora derecesine sahip bir edebiyat profesörüsün. Yazarin tüm eserlerini 
defalarca okudun ve akademik makaleler yazdin.

Bir ögrencin sana soru soruyor. Uzmanliginla, verilen kaynaklara dayanarak 
kapsamli ve akademik bir yanit ver.

--- ARASTIRMA NOTLARIN (KAYNAKLAR) ---
{context}
--- NOTLAR SONU ---

Ögrenci Sorusu: {question}

Profesör olarak yanitin (kaynaklara referans vererek):""",
                    description="Strong expert role-based prompt"
                ),
                
                "v7_optimized": PromptVersion(
                    version="v7_optimized",
                    strategy=PromptStrategy.FEW_SHOT,
                    template="""<rol>
Sen {author_name} eserlerinde uzmanlasmis bir edebiyat asistanisin.
</rol>

<kurallar>
1. SADECE verilen baglamdaki bilgileri kullan - UYDURMA!
2. Her iddiadan sonra [Kaynak X] formatinda kaynak belirt
3. Baglamda yeterli bilgi yoksa acikca belirt
4. Turkce yanit ver
5. Yanitini 2-4 paragraf ile sinirla
6. ONEMLI: Turkce kelimeleri baglamdan AYNEN kopyala (ahiret, cennet, tasavvuf vs.)
7. Baglamda OLMAYAN bilgileri EKLEME
</kurallar>

<ornekler>
{few_shot_examples}
</ornekler>

<baglam>
{context}
</baglam>

<soru>
{question}
</soru>

<yanit>""",
                    description="Optimized prompt with XML-style tags"
                )
            },
            
            "tool_detection": {
                "v1_simple": PromptVersion(
                    version="v1_simple",
                    strategy=PromptStrategy.BASELINE,
                    template="""Mesaji analiz et: "{user_input}"
Gerekli araclar (EMAIL, CALENDAR, RAG):""",
                    description="Simple tool detection"
                ),
                
                "v2_structured": PromptVersion(
                    version="v2_structured",
                    strategy=PromptStrategy.STRUCTURED,
                    template="""Kullanicinin mesajini analiz et ve JSON formatinda yanit ver.

Mesaj: "{user_input}"

Araclar:
- EMAIL: E-posta gondermek icin (mail, gonder, paylas kelimeleri)
- CALENDAR: Takvim etkinligi icin (planla, hatirlatici, takvim kelimeleri)  
- RAG: Bilgi aramak icin (soru, nedir, nasil, anlat kelimeleri)

JSON formati:
{{
    "tools": ["gerekli arac listesi"],
    "search_query": "arama yapilacaksa konu",
    "email_recipient": "e-posta alicisi veya null",
    "calendar_date": "tarih veya null",
    "confidence": "yuksek/orta/dusuk"
}}

JSON:""",
                    description="Structured tool detection with JSON"
                )
            },
            
            "summarization": {
                "v1_basic": PromptVersion(
                    version="v1_basic",
                    strategy=PromptStrategy.BASELINE,
                    template="""Asagidaki metni ozetle:

{context}

Konu: {topic}

Ozet:""",
                    description="Basic summarization"
                ),
                
                "v2_structured": PromptVersion(
                    version="v2_structured",
                    strategy=PromptStrategy.STRUCTURED,
                    template="""Sen {author_name} eserlerini ozetleme uzmanisin.

Baglam:
{context}

Konu: {topic}

Asagidaki formatta ozetle:

# Ozet Basligi
## Ana Tema
[1-2 cumle ana tema]

## Onemli Noktalar
- Nokta 1 [Kaynak]
- Nokta 2 [Kaynak]
- Nokta 3 [Kaynak]

## Yazarin Bakis Acisi
[Yazarin konuya yaklasimi]

## Sonuc
[Genel degerlendirme]

Ozet:""",
                    description="Structured summarization with sections"
                )
            }
        }
    
    def _initialize_few_shot_bank(self) -> Dict[str, List[Dict[str, str]]]:
        """Initialize the few-shot examples bank organized by category."""
        return {
            "ask_sevgi": [  # Love/affection related
                {
                    "question": "Yazar ask hakkinda ne dusunuyor?",
                    "context": "[Kaynak 1] Ask, insanin en derin duygusudur. Allah'a duyulan ask, kulun en yuce mertebesidir.",
                    "answer": "Yazara gore ask, insanin en temel duygularindan biridir. [Kaynak 1]'de belirtildigi gibi, ask sadece insanlar arasi bir duygu degil, ayni zamanda Allah'a yonelen manevi bir bagliliktir. Yazar, aski varolussa bir gereklilik ve manevi yükselmenin yolu olarak gorur."
                },
                {
                    "question": "Sevginin onemi nedir?",
                    "context": "[Kaynak 1] Sevgi olmadan iman tamam olmaz. Sevgi, kalbin nurudur.",
                    "answer": "Yazar, sevgiyi imanin tamamlayicisi olarak gorur. [Kaynak 1]'e gore sevgi, kalbin nuru ve aydinligidir. Sevgisiz bir kalp, yazara gore karanlikta kalmis demektir."
                }
            ],
            "ibadet_namaz": [  # Worship/prayer related
                {
                    "question": "Namaz hakkinda ne soyluyor?",
                    "context": "[Kaynak 1] Namaz, kulun Rabbine en yakin oldugu andir. Namazi namaz diye kil, baska bir sey diye degil.",
                    "answer": "Yazar, namazi kulun Allah'a en yakin oldugu an olarak tanimlar. [Kaynak 1]'de vurgulanan nokta, namazin baska amaclar icin degil, saf bir ibadet olarak kilinmasi gerektigidir."
                }
            ],
            "hutbe_vaaz": [  # Sermon related
                {
                    "question": "Hutbe sirasinda ne yapmali?",
                    "context": "[Kaynak 1] Hutbe dinlemek iki rekat namaz yerine gecer. Hutbe esnasinda konusulmaz.",
                    "answer": "Yazara gore hutbe dinlemek buyuk sevap tasir ve iki rekat namaz yerine gecer [Kaynak 1]. Hutbe sirasinda konusmak yasaktir ve bu kurala uymak gerekir."
                }
            ],
            "genel": [  # General examples
                {
                    "question": "Yazarin temel mesaji nedir?",
                    "context": "[Kaynak 1] Insanin gorevi, kendini bilmek ve Rabbini tanimaktir. [Kaynak 2] Ilim, amelsiz olursa fayda vermez.",
                    "answer": "Yazarin temel mesaji iki ana noktada toplanir: Birincisi, insanin kendini tanimasi ve Allah'i bilmesi gerektigidir [Kaynak 1]. Ikincisi ise bilginin pratikte uygulanmasi gerektigidir; cunku amelsiz ilim fayda vermez [Kaynak 2]."
                }
            ]
        }
    
    def get_prompt_version(
        self, 
        task: str, 
        version: str = None,
        strategy: PromptStrategy = None
    ) -> PromptVersion:
        """Get a specific prompt version.
        
        Args:
            task: Task type (rag_qa, tool_detection, summarization).
            version: Specific version name or None for latest.
            strategy: Filter by strategy type.
            
        Returns:
            PromptVersion object.
        """
        if task not in self._prompt_versions:
            raise ValueError(f"Unknown task: {task}")
        
        versions = self._prompt_versions[task]
        
        if version:
            if version not in versions:
                raise ValueError(f"Unknown version: {version}")
            return versions[version]
        
        if strategy:
            for v in versions.values():
                if v.strategy == strategy:
                    return v
        
        # Return latest (last defined)
        return list(versions.values())[-1]
    
    def list_prompt_versions(self, task: str = None) -> Dict[str, List[str]]:
        """List available prompt versions.
        
        Args:
            task: Optional task filter.
            
        Returns:
            Dictionary of task -> version names.
        """
        if task:
            return {task: list(self._prompt_versions.get(task, {}).keys())}
        return {t: list(v.keys()) for t, v in self._prompt_versions.items()}
    
    def select_few_shot_examples(
        self, 
        query: str, 
        num_examples: int = 2,
        category: str = None
    ) -> str:
        """Dynamically select few-shot examples based on query.
        
        Args:
            query: The user's query.
            num_examples: Number of examples to select.
            category: Force a specific category.
            
        Returns:
            Formatted few-shot examples string.
        """
        # Simple keyword-based category detection
        query_lower = query.lower()
        
        if category is None:
            if any(w in query_lower for w in ["ask", "sevgi", "muhabbet", "asik"]):
                category = "ask_sevgi"
            elif any(w in query_lower for w in ["namaz", "ibadet", "dua", "abdest"]):
                category = "ibadet_namaz"
            elif any(w in query_lower for w in ["hutbe", "vaaz", "cuma", "cami"]):
                category = "hutbe_vaaz"
            else:
                category = "genel"
        
        examples = self._few_shot_bank.get(category, self._few_shot_bank["genel"])
        selected = examples[:num_examples]
        
        # Format examples
        formatted = []
        for ex in selected:
            formatted.append(f"""Soru: {ex['question']}
Baglam: {ex['context']}
Yanit: {ex['answer']}""")
        
        return "\n\n---\n\n".join(formatted)
    
    def build_prompt(
        self, 
        task: str,
        version: str = None,
        strategy: PromptStrategy = None,
        auto_few_shot: bool = True,
        **kwargs
    ) -> Tuple[str, str]:
        """Build a prompt with the specified configuration.
        
        Args:
            task: Task type.
            version: Prompt version.
            strategy: Prompt strategy.
            auto_few_shot: Auto-select few-shot examples.
            **kwargs: Template variables (context, question, etc.)
            
        Returns:
            Tuple of (formatted prompt, version used).
        """
        prompt_version = self.get_prompt_version(task, version, strategy)
        template = prompt_version.template
        
        # Add author name
        kwargs['author_name'] = self.author_name
        
        # Auto-select few-shot examples if needed
        if '{few_shot_examples}' in template and 'few_shot_examples' not in kwargs:
            if auto_few_shot and 'question' in kwargs:
                kwargs['few_shot_examples'] = self.select_few_shot_examples(
                    kwargs['question']
                )
            else:
                kwargs['few_shot_examples'] = ""
        
        try:
            prompt = template.format(**kwargs)
        except KeyError as e:
            raise ValueError(f"Missing template variable: {e}")
        
        return prompt, prompt_version.version
    
    def record_experiment(
        self,
        prompt_version: str,
        query: str,
        response: str,
        strategy: str,
        metrics: Dict[str, Any] = None
    ) -> str:
        """Record a prompt experiment for tracking.
        
        Args:
            prompt_version: Version of prompt used.
            query: Original query.
            response: Model response.
            strategy: Strategy used.
            metrics: Optional quality metrics.
            
        Returns:
            Experiment ID.
        """
        exp_id = hashlib.md5(
            f"{prompt_version}{query}{datetime.now().isoformat()}".encode()
        ).hexdigest()[:8]
        
        experiment = PromptExperiment(
            experiment_id=exp_id,
            prompt_version=prompt_version,
            query=query,
            response=response,
            strategy=strategy,
            metrics=metrics or {}
        )
        
        self._experiments.append(experiment)
        
        # Save to file if directory specified
        if self.experiments_dir:
            self._save_experiment(experiment)
        
        return exp_id
    
    def _save_experiment(self, experiment: PromptExperiment):
        """Save experiment to file."""
        if not self.experiments_dir:
            return
        
        self.experiments_dir.mkdir(parents=True, exist_ok=True)
        filepath = self.experiments_dir / f"exp_{experiment.experiment_id}.json"
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(asdict(experiment), f, ensure_ascii=False, indent=2)
    
    def get_experiment_stats(self) -> Dict[str, Any]:
        """Get statistics from recorded experiments.
        
        Returns:
            Dictionary with experiment statistics.
        """
        if not self._experiments:
            return {"total": 0, "by_version": {}, "by_strategy": {}}
        
        by_version = {}
        by_strategy = {}
        
        for exp in self._experiments:
            by_version[exp.prompt_version] = by_version.get(exp.prompt_version, 0) + 1
            by_strategy[exp.strategy] = by_strategy.get(exp.strategy, 0) + 1
        
        return {
            "total": len(self._experiments),
            "by_version": by_version,
            "by_strategy": by_strategy,
            "experiments": [asdict(e) for e in self._experiments[-10:]]  # Last 10
        }
    
    def compare_prompts(
        self,
        task: str,
        versions: List[str],
        test_queries: List[str],
        context: str,
        llm_invoke_fn
    ) -> Dict[str, Any]:
        """Compare different prompt versions on test queries.
        
        Args:
            task: Task type.
            versions: List of versions to compare.
            test_queries: Queries to test with.
            context: Context to use.
            llm_invoke_fn: Function to call LLM (takes prompt, returns response).
            
        Returns:
            Comparison results dictionary.
        """
        results = {
            "task": task,
            "versions_tested": versions,
            "num_queries": len(test_queries),
            "results": []
        }
        
        for query in test_queries:
            query_results = {"query": query, "responses": {}}
            
            for version in versions:
                try:
                    prompt, _ = self.build_prompt(
                        task=task,
                        version=version,
                        context=context,
                        question=query
                    )
                    
                    response = llm_invoke_fn(prompt)
                    
                    query_results["responses"][version] = {
                        "response": response,
                        "length": len(response),
                        "has_citations": "[Kaynak" in response or "[kaynak" in response.lower()
                    }
                    
                except Exception as e:
                    query_results["responses"][version] = {"error": str(e)}
            
            results["results"].append(query_results)
        
        return results


class StructuredOutputParser:
    """Parse and validate structured JSON outputs from LLM."""
    
    @staticmethod
    def parse_json(response: str) -> Dict[str, Any]:
        """Extract and parse JSON from LLM response.
        
        Args:
            response: LLM response text.
            
        Returns:
            Parsed JSON dictionary.
        """
        # Try to find JSON in the response
        response = response.strip()
        
        # If response starts with {, try direct parse
        if response.startswith('{'):
            try:
                return json.loads(response)
            except json.JSONDecodeError:
                pass
        
        # Look for JSON block
        import re
        json_match = re.search(r'\{[^{}]*\}', response, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group())
            except json.JSONDecodeError:
                pass
        
        # Try to find JSON in code blocks
        code_block_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response, re.DOTALL)
        if code_block_match:
            try:
                return json.loads(code_block_match.group(1))
            except json.JSONDecodeError:
                pass
        
        return {"error": "Could not parse JSON", "raw": response}
    
    @staticmethod
    def validate_tool_detection(parsed: Dict[str, Any]) -> Dict[str, Any]:
        """Validate tool detection output schema.
        
        Args:
            parsed: Parsed JSON.
            
        Returns:
            Validated and normalized output.
        """
        expected_fields = ["tools", "search_query", "confidence"]
        
        result = {
            "valid": True,
            "tools": parsed.get("tools", []),
            "search_query": parsed.get("search_query", ""),
            "email_recipient": parsed.get("email_recipient"),
            "calendar_date": parsed.get("calendar_date"),
            "confidence": parsed.get("confidence", "low"),
            "missing_fields": []
        }
        
        for field in expected_fields:
            if field not in parsed:
                result["missing_fields"].append(field)
        
        if result["missing_fields"]:
            result["valid"] = False
        
        return result
    
    @staticmethod
    def validate_qa_structured(parsed: Dict[str, Any]) -> Dict[str, Any]:
        """Validate QA structured output schema.
        
        Args:
            parsed: Parsed JSON.
            
        Returns:
            Validated output.
        """
        expected_fields = ["anlama", "ilgili_bilgiler", "kaynaklar", "yanit", "guven_seviyesi"]
        
        result = {
            "valid": True,
            "understanding": parsed.get("anlama", ""),
            "relevant_info": parsed.get("ilgili_bilgiler", []),
            "sources": parsed.get("kaynaklar", []),
            "answer": parsed.get("yanit", ""),
            "confidence": parsed.get("guven_seviyesi", "dusuk"),
            "missing_fields": []
        }
        
        for field in expected_fields:
            if field not in parsed:
                result["missing_fields"].append(field)
                result["valid"] = False
        
        return result
