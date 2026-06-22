"""Document loader for PDF and Word files."""

from pathlib import Path
from typing import List, Dict, Any
import fitz  # PyMuPDF
from docx import Document


class DocumentLoader:
    """Load documents from PDF and Word files."""
    
    SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".doc"}
    
    def __init__(self, documents_path: Path):
        """Initialize the document loader.
        
        Args:
            documents_path: Path to the directory containing documents.
        """
        self.documents_path = Path(documents_path)
        
    def load_all(self) -> List[Dict[str, Any]]:
        """Load all documents from the documents directory.
        
        Returns:
            List of document dictionaries with 'content', 'metadata' keys.
        """
        documents = []
        
        if not self.documents_path.exists():
            print(f"Warning: Documents directory does not exist: {self.documents_path}")
            return documents
            
        for file_path in self.documents_path.iterdir():
            if file_path.suffix.lower() in self.SUPPORTED_EXTENSIONS:
                try:
                    doc = self.load_file(file_path)
                    if doc:
                        documents.append(doc)
                        print(f"Loaded: {file_path.name}")
                except Exception as e:
                    print(f"Error loading {file_path.name}: {e}")
                    
        print(f"Total documents loaded: {len(documents)}")
        return documents
    
    def load_file(self, file_path: Path) -> Dict[str, Any] | None:
        """Load a single file.
        
        Args:
            file_path: Path to the file.
            
        Returns:
            Document dictionary or None if loading fails.
        """
        file_path = Path(file_path)
        
        if file_path.suffix.lower() == ".pdf":
            return self._load_pdf(file_path)
        elif file_path.suffix.lower() in {".docx", ".doc"}:
            return self._load_word(file_path)
        else:
            print(f"Unsupported file type: {file_path.suffix}")
            return None
    
    def _load_pdf(self, file_path: Path) -> Dict[str, Any]:
        """Load a PDF file.
        
        Args:
            file_path: Path to the PDF file.
            
        Returns:
            Document dictionary with content and metadata.
        """
        pages = []
        
        with fitz.open(file_path) as pdf:
            for page_num, page in enumerate(pdf, start=1):
                text = page.get_text()
                if text.strip():
                    pages.append({
                        "content": text,
                        "page_number": page_num
                    })
        
        # Combine all pages into one document with page markers
        full_content = ""
        for page in pages:
            full_content += f"\n[Sayfa {page['page_number']}]\n{page['content']}"
        
        return {
            "content": full_content.strip(),
            "metadata": {
                "source": file_path.name,
                "file_path": str(file_path),
                "file_type": "pdf",
                "total_pages": len(pages)
            },
            "pages": pages  # Keep individual pages for reference
        }
    
    def _load_word(self, file_path: Path) -> Dict[str, Any]:
        """Load a Word document.
        
        Args:
            file_path: Path to the Word file.
            
        Returns:
            Document dictionary with content and metadata.
        """
        doc = Document(file_path)
        
        paragraphs = []
        for para in doc.paragraphs:
            if para.text.strip():
                paragraphs.append(para.text)
        
        full_content = "\n\n".join(paragraphs)
        
        return {
            "content": full_content,
            "metadata": {
                "source": file_path.name,
                "file_path": str(file_path),
                "file_type": "docx",
                "total_paragraphs": len(paragraphs)
            }
        }
    
    def get_document_stats(self) -> Dict[str, Any]:
        """Get statistics about the documents directory.
        
        Returns:
            Dictionary with document statistics.
        """
        stats = {
            "total_files": 0,
            "pdf_files": 0,
            "word_files": 0,
            "unsupported_files": 0,
            "files": []
        }
        
        if not self.documents_path.exists():
            return stats
            
        for file_path in self.documents_path.iterdir():
            if file_path.is_file():
                stats["total_files"] += 1
                stats["files"].append(file_path.name)
                
                if file_path.suffix.lower() == ".pdf":
                    stats["pdf_files"] += 1
                elif file_path.suffix.lower() in {".docx", ".doc"}:
                    stats["word_files"] += 1
                else:
                    stats["unsupported_files"] += 1
                    
        return stats
