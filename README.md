# Turkish Author RAG Agent

<p align="center">
  <img src="images/logo.png" alt="Project Logo" width="200"/>
</p>

An end-to-end Retrieval-Augmented Generation (RAG) system with agentic tool-use capabilities, built for querying a Turkish author's writings using a locally-run open-source LLM. Developed as a term project for **DSAI 585 — Generative AI** at Bogazici University.

## Highlights

- **Full RAG pipeline** — document ingestion, multilingual embeddings, cross-encoder reranking, and cited answers
- **7 prompt engineering strategies** — systematically compared (baseline → few-shot → CoT → structured → role-based → optimized)
- **Agentic tool use** — email and calendar tools with JSON-based routing and self-verification
- **Turkish language support** — query expansion with synonym dictionaries, multilingual embedding & reranker models
- **100% local** — runs entirely on your machine via Ollama, no API keys needed

## Architecture

```
User Query
    │
    ▼
┌─────────────────────┐
│   Query Expansion    │  Turkish synonym expansion
│   (retriever.py)     │
└─────────┬───────────┘
          ▼
┌─────────────────────┐
│  Vector Search       │  ChromaDB + multilingual-e5-base embeddings
│  (vectorstore.py)    │  Top-10 candidates, cosine similarity ≥ 0.3
└─────────┬───────────┘
          ▼
┌─────────────────────┐
│  Cross-Encoder       │  mmarco-mMiniLMv2-L12 reranker
│  Reranking           │  Top-5 after precision reranking
│  (retriever.py)      │
└─────────┬───────────┘
          ▼
┌─────────────────────┐
│  Prompt Builder      │  v7 optimized: XML tags + few-shot + grounding rules
│  (prompt_optimizer)  │
└─────────┬───────────┘
          ▼
┌─────────────────────┐
│  LLM Generation      │  Ollama (Llama 3.1:8b / Qwen 2.5:7b)
│  (chain.py)          │  Temperature: 0.3 for factual accuracy
└─────────┬───────────┘
          ▼
┌─────────────────────┐
│  Agent Router        │  Tool detection → email / calendar / RAG
│  (agent.py)          │  Self-verification of tool outputs
└─────────┬───────────┘
          ▼
    Cited Response + Tool Outputs (.txt emails, .ics events)
```

## Prompt Engineering Experiments

Seven prompt versions were systematically evaluated:

| Version | Strategy | Description |
|---------|----------|-------------|
| v1 | Baseline | Minimal instructions |
| v2 | Instructed | Clear rules, no examples |
| v3 | Few-shot | Dynamic example selection by query category |
| v4 | Chain-of-Thought | Step-by-step reasoning |
| v5 | Structured | JSON output schema |
| v6 | Role-based | Expert professor persona |
| **v7** | **Optimized** | **XML tags + few-shot + grounding rules (best)** |

<p align="center">
  <img src="images/comparison_chart.png" alt="Prompt Comparison" width="600"/>
  <br/>
  <em>Response quality comparison across prompt versions</em>
</p>

<p align="center">
  <img src="images/boxplot_response_length.png" alt="Response Length Distribution" width="600"/>
  <br/>
  <em>Response length distribution by prompt strategy</em>
</p>

## Project Structure

```
├── main.py                     # Entry point (ingest, chat, status, search)
├── config.py                   # All hyperparameters in one place
├── requirements.txt            # Python dependencies
├── src/
│   ├── cli.py                  # Rich CLI with progress indicators
│   ├── ingestion/
│   │   ├── document_loader.py  # PDF + DOCX loading
│   │   └── chunker.py          # Recursive text splitting
│   ├── rag/
│   │   ├── embeddings.py       # multilingual-e5-base wrapper
│   │   ├── vectorstore.py      # ChromaDB operations
│   │   ├── retriever.py        # Query expansion + cross-encoder reranking
│   │   └── chain.py            # RAG chain with prompt versioning
│   ├── prompts/
│   │   ├── templates.py        # Prompt templates (QA, summary, tool detection)
│   │   ├── prompt_optimizer.py # 7-version prompt framework + A/B testing
│   │   └── few_shot.py         # Category-based few-shot example bank
│   └── agents/
│       ├── agent.py            # Orchestrator with self-verification
│       └── tools.py            # Email (simulated/SMTP) + Calendar (.ics)
├── data/documents/             # Place your PDF/DOCX files here
├── images/                     # Evaluation charts and screenshots
├── docs/
│   ├── report.pdf              # Full academic report (LaTeX)
│   └── report.tex              # LaTeX source
├── test_*.py                   # Test scripts (ingestion, RAG, e2e, prompts)
├── LICENSE
└── .gitignore
```

## Getting Started

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com/) installed and running
- 8 GB+ GPU VRAM recommended (CPU works with reduced speed)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/ogzesen/RAG-Author-Assistant.git
cd RAG-Author-Assistant

# 2. Install dependencies
pip install -r requirements.txt

# 3. Pull the LLM model
ollama pull llama3.1:8b
# or for better Turkish support:
ollama pull qwen2.5:7b
```

### Usage

```bash
# Add your documents to data/documents/ (PDF or DOCX)

# Ingest documents into the vector database
python main.py ingest

# Start interactive chat
python main.py chat

# Check system status
python main.py status

# Direct search
python main.py search "aşk hakkında ne söylüyor"
```

### Example Interaction

```
Siz: Yazar aşk hakkında ne düşünüyor?

Asistan: Yazara göre aşk, insanın en temel duygularından biridir.
[Kaynak 1]'de belirtildiği gibi, aşk sadece insanlar arası bir duygu değil,
aynı zamanda Allah'a yönelen manevi bir bağlılıktır...

📚 Kaynaklar: cami-sohbet.docx, hutbe.docx

Siz: Bu konuları özetle ve mail at

Asistan: [Summary of the topic]
✉️ E-posta simüle edildi ve kaydedildi: output/email_20250117_143022.txt

Siz: Yarın için bir okuma seansı planla

Asistan: 📅 Takvim etkinliği oluşturuldu: Muzaffer Ozak Okuma Seansı
   Başlangıç: 2025-01-18T10:00:00+03:00
```

## Configuration

Key parameters in `config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `OLLAMA_MODEL` | `qwen2.5:7b` | LLM model via Ollama |
| `EMBEDDING_MODEL` | `intfloat/multilingual-e5-base` | Multilingual embedding model |
| `RERANKER_MODEL` | `mmarco-mMiniLMv2-L12-H384-v1` | Cross-encoder reranker |
| `CHUNK_SIZE` | `2000` | Characters per chunk |
| `CHUNK_OVERLAP` | `800` | Overlap between chunks |
| `TOP_K_RETRIEVAL` | `10` | Initial retrieval candidates |
| `TOP_K_RERANK` | `5` | Final results after reranking |

## Tech Stack

| Component | Technology |
|-----------|------------|
| LLM | Llama 3.1:8b / Qwen 2.5:7b (via Ollama) |
| Embeddings | intfloat/multilingual-e5-base |
| Reranker | cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 |
| Vector DB | ChromaDB |
| Framework | LangChain |
| Document Loading | PyMuPDF, python-docx |
| CLI | Click + Rich |
| Calendar | icalendar (.ics generation) |

## Course Objectives Covered

1. **Prompting & Prompt Optimization** — 7 versioned strategies with A/B testing framework, few-shot selection, structured outputs
2. **RAG Pipeline** — Document ingestion, recursive chunking, multilingual embeddings, cross-encoder reranking, citation/grounding
3. **Agentic Workflows** — Tool detection and routing, email/calendar execution, self-verification of outputs

## License

MIT License — see [LICENSE](LICENSE) for details.
