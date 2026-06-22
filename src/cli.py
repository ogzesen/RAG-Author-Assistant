"""Command-line interface for the Turkish Author RAG Agent."""

import click
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn
from pathlib import Path

import config
from .ingestion import DocumentLoader, TextChunker
from .rag import EmbeddingManager, VectorStoreManager, RAGRetriever, RAGChain
from .agents import TurkishAuthorAgent, EmailTool, CalendarTool


console = Console()


def create_agent() -> TurkishAuthorAgent:
    """Create and initialize the agent with all components."""
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console
    ) as progress:
        # Initialize components
        progress.add_task("Embedding modeli yükleniyor...", total=None)
        embedding_manager = EmbeddingManager(model_name=config.EMBEDDING_MODEL)
        
        progress.add_task("Vektör veritabanı başlatılıyor...", total=None)
        vectorstore = VectorStoreManager(
            persist_directory=config.VECTORDB_DIR,
            embedding_manager=embedding_manager
        )
        
        progress.add_task("Retriever hazırlanıyor...", total=None)
        retriever = RAGRetriever(
            vectorstore=vectorstore,
            reranker_model=config.RERANKER_MODEL,
            use_reranker=True
        )
        
        progress.add_task("RAG zinciri oluşturuluyor...", total=None)
        rag_chain = RAGChain(
            retriever=retriever,
            model_name=config.OLLAMA_MODEL,
            base_url=config.OLLAMA_BASE_URL,
            author_name=config.AUTHOR_NAME
        )
        
        # Create tools
        email_tool = EmailTool(simulate=True)
        calendar_tool = CalendarTool()
        
        # Create agent
        agent = TurkishAuthorAgent(
            rag_chain=rag_chain,
            email_tool=email_tool,
            calendar_tool=calendar_tool,
            author_name=config.AUTHOR_NAME
        )
    
    return agent


@click.group()
def cli():
    """Turkish Author RAG Agent - Yazarın eserleri hakkında sorular sorun."""
    pass


@cli.command()
@click.option(
    "--path", "-p",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Belge dizini yolu (varsayılan: data/documents)"
)
@click.option(
    "--clear", "-c",
    is_flag=True,
    help="Mevcut veritabanını temizle ve yeniden oluştur"
)
def ingest(path: Path, clear: bool):
    """Belgeleri yükle ve vektör veritabanına ekle."""
    
    documents_path = path or config.DOCUMENTS_DIR
    
    console.print(Panel(
        f"[bold blue]Belge Yükleme[/bold blue]\n"
        f"Dizin: {documents_path}",
        title="📚 Ingestion"
    ))
    
    # Check if directory exists and has files
    if not documents_path.exists():
        console.print(f"[red]Hata: Dizin bulunamadı: {documents_path}[/red]")
        console.print(f"[yellow]Lütfen belgelerinizi şu dizine koyun: {config.DOCUMENTS_DIR}[/yellow]")
        return
    
    # Load documents
    loader = DocumentLoader(documents_path)
    stats = loader.get_document_stats()
    
    if stats["total_files"] == 0:
        console.print("[yellow]Uyarı: Dizinde belge bulunamadı![/yellow]")
        console.print(f"[yellow]Desteklenen formatlar: PDF, DOCX[/yellow]")
        return
    
    # Show stats
    table = Table(title="Belge İstatistikleri")
    table.add_column("Tür", style="cyan")
    table.add_column("Sayı", style="magenta")
    table.add_row("PDF Dosyaları", str(stats["pdf_files"]))
    table.add_row("Word Dosyaları", str(stats["word_files"]))
    table.add_row("Toplam", str(stats["total_files"]))
    console.print(table)
    
    # Load and chunk documents
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console
    ) as progress:
        task = progress.add_task("Belgeler yükleniyor...", total=None)
        documents = loader.load_all()
        
        if not documents:
            console.print("[red]Hata: Hiçbir belge yüklenemedi![/red]")
            return
        
        progress.update(task, description="Belgeler parçalanıyor...")
        chunker = TextChunker(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP
        )
        chunks = chunker.chunk_documents(documents)
        
        progress.update(task, description="Vektör veritabanı hazırlanıyor...")
        embedding_manager = EmbeddingManager(model_name=config.EMBEDDING_MODEL)
        vectorstore = VectorStoreManager(
            persist_directory=config.VECTORDB_DIR,
            embedding_manager=embedding_manager
        )
        
        if clear:
            progress.update(task, description="Mevcut veritabanı temizleniyor...")
            vectorstore.clear_collection()
        
        progress.update(task, description="Embeddingler oluşturuluyor ve kaydediliyor...")
        vectorstore.add_documents(chunks)
    
    # Show chunk stats
    chunk_stats = chunker.get_chunk_stats(chunks)
    console.print(Panel(
        f"[green]✓ Belgeler başarıyla işlendi![/green]\n\n"
        f"Toplam parça: {chunk_stats['total_chunks']}\n"
        f"Ortalama boyut: {chunk_stats['avg_chunk_size']:.0f} karakter\n"
        f"Toplam karakter: {chunk_stats['total_characters']:,}",
        title="✅ Tamamlandı"
    ))


@cli.command()
def chat():
    """Etkileşimli sohbet modunu başlat."""
    
    console.print(Panel(
        f"[bold blue]{config.AUTHOR_NAME} Eserleri Asistanı[/bold blue]\n\n"
        "Yazarın eserleri hakkında sorular sorabilir,\n"
        "özet isteyebilir ve takvim/e-posta araçlarını kullanabilirsiniz.\n\n"
        "[dim]Çıkmak için 'quit' veya 'çık' yazın.[/dim]",
        title="🤖 Hoş Geldiniz"
    ))
    
    # Check if vectorstore has documents
    embedding_manager = EmbeddingManager(model_name=config.EMBEDDING_MODEL)
    vectorstore = VectorStoreManager(
        persist_directory=config.VECTORDB_DIR,
        embedding_manager=embedding_manager
    )
    stats = vectorstore.get_collection_stats()
    
    if stats["document_count"] == 0:
        console.print(Panel(
            "[yellow]Uyarı: Vektör veritabanında belge bulunamadı![/yellow]\n\n"
            "Önce belgeleri yükleyin:\n"
            "[cyan]python main.py ingest --path ./data/documents[/cyan]",
            title="⚠️ Dikkat"
        ))
        return
    
    console.print(f"[dim]Veritabanında {stats['document_count']} belge parçası mevcut.[/dim]\n")
    
    # Initialize agent
    try:
        agent = create_agent()
    except Exception as e:
        console.print(f"[red]Hata: Agent başlatılamadı: {e}[/red]")
        console.print("[yellow]Ollama'nın çalıştığından emin olun: ollama serve[/yellow]")
        return
    
    # Chat loop
    while True:
        try:
            user_input = console.input("\n[bold green]Siz:[/bold green] ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() in ["quit", "exit", "çık", "q"]:
                console.print("[dim]Görüşmek üzere![/dim]")
                break
            
            if user_input.lower() in ["clear", "temizle"]:
                agent.clear_history()
                console.print("[dim]Sohbet geçmişi temizlendi.[/dim]")
                continue
            
            if user_input.lower() in ["help", "yardım"]:
                show_help()
                continue
            
            # Process input
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=console,
                transient=True
            ) as progress:
                progress.add_task("Düşünüyorum...", total=None)
                result = agent.process(user_input)
            
            # Display response
            console.print(f"\n[bold blue]Asistan:[/bold blue]")
            console.print(Panel(result["final_response"], border_style="blue"))
            
            # Show tools used
            if result["tools_used"]:
                tools_str = ", ".join(result["tools_used"])
                console.print(f"[dim]Kullanılan araçlar: {tools_str}[/dim]")
            
            # Show self-check results if there were issues
            if not result["self_check"]["passed"]:
                for issue in result["self_check"]["issues"]:
                    console.print(f"[yellow]⚠️ {issue}[/yellow]")
                    
        except KeyboardInterrupt:
            console.print("\n[dim]Görüşmek üzere![/dim]")
            break
        except Exception as e:
            console.print(f"[red]Hata: {e}[/red]")


@cli.command()
def status():
    """Sistem durumunu göster."""
    
    console.print(Panel("[bold]Sistem Durumu[/bold]", title="📊 Status"))
    
    table = Table()
    table.add_column("Bileşen", style="cyan")
    table.add_column("Durum", style="green")
    table.add_column("Detay", style="dim")
    
    # Check documents directory
    doc_count = 0
    if config.DOCUMENTS_DIR.exists():
        doc_count = len(list(config.DOCUMENTS_DIR.glob("*.*")))
    table.add_row(
        "Belgeler Dizini",
        "✓" if doc_count > 0 else "✗",
        f"{doc_count} dosya" if doc_count > 0 else "Boş"
    )
    
    # Check vector database
    try:
        embedding_manager = EmbeddingManager(model_name=config.EMBEDDING_MODEL)
        vectorstore = VectorStoreManager(
            persist_directory=config.VECTORDB_DIR,
            embedding_manager=embedding_manager
        )
        stats = vectorstore.get_collection_stats()
        table.add_row(
            "Vektör Veritabanı",
            "✓" if stats["document_count"] > 0 else "✗",
            f"{stats['document_count']} parça"
        )
    except Exception as e:
        table.add_row("Vektör Veritabanı", "✗", str(e))
    
    # Check Ollama
    try:
        from langchain_ollama import OllamaLLM
        llm = OllamaLLM(model=config.OLLAMA_MODEL, base_url=config.OLLAMA_BASE_URL)
        llm.invoke("test")
        table.add_row("Ollama", "✓", config.OLLAMA_MODEL)
    except Exception as e:
        table.add_row("Ollama", "✗", "Bağlantı yok - 'ollama serve' çalıştırın")
    
    # Check output directory
    output_files = list(config.OUTPUT_DIR.glob("*.*")) if config.OUTPUT_DIR.exists() else []
    table.add_row(
        "Çıktı Dizini",
        "✓",
        f"{len(output_files)} dosya"
    )
    
    console.print(table)
    
    # Configuration info
    console.print("\n[bold]Yapılandırma:[/bold]")
    config_table = Table(show_header=False)
    config_table.add_column("Ayar", style="cyan")
    config_table.add_column("Değer")
    config_table.add_row("LLM Model", config.OLLAMA_MODEL)
    config_table.add_row("Embedding Model", config.EMBEDDING_MODEL)
    config_table.add_row("Chunk Size", str(config.CHUNK_SIZE))
    config_table.add_row("Author Name", config.AUTHOR_NAME)
    console.print(config_table)


@cli.command()
@click.argument("query")
@click.option("--top-k", "-k", default=3, help="Döndürülecek sonuç sayısı")
def search(query: str, top_k: int):
    """Vektör veritabanında arama yap."""
    
    console.print(f"[bold]Arama:[/bold] {query}\n")
    
    try:
        embedding_manager = EmbeddingManager(model_name=config.EMBEDDING_MODEL)
        vectorstore = VectorStoreManager(
            persist_directory=config.VECTORDB_DIR,
            embedding_manager=embedding_manager
        )
        
        results = vectorstore.search(query, top_k=top_k)
        
        if not results:
            console.print("[yellow]Sonuç bulunamadı.[/yellow]")
            return
        
        for i, result in enumerate(results, 1):
            source = result.get("metadata", {}).get("source", "Bilinmeyen")
            similarity = result.get("similarity", 0)
            content = result.get("content", "")[:300]
            
            console.print(Panel(
                f"[dim]Kaynak: {source} | Benzerlik: {similarity:.3f}[/dim]\n\n{content}...",
                title=f"📄 Sonuç {i}"
            ))
            
    except Exception as e:
        console.print(f"[red]Hata: {e}[/red]")


def show_help():
    """Show help information."""
    help_text = """
## Kullanılabilir Komutlar

### Sohbet içinde:
- **quit/çık** - Programdan çık
- **clear/temizle** - Sohbet geçmişini temizle
- **help/yardım** - Bu yardım mesajını göster

### Örnek Sorular:
- "Yazar aşk hakkında ne düşünüyor?"
- "Son kitabının özeti nedir?"
- "İstanbul'u nasıl anlatıyor?"

### Araç Kullanımı:
- "...özetle ve mail at" - E-posta gönderir
- "Yarın için okuma seansı planla" - Takvim etkinliği oluşturur
"""
    console.print(Markdown(help_text))


if __name__ == "__main__":
    cli()
