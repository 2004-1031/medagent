"""
Structured Query Tool - metadata and section lookups for medical textbooks
Implements tool for navigating the curated knowledge base with structured filters.
"""
import sys
from pathlib import Path
from typing import Dict, List, Optional, Any
import re

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from smolagents import Tool
from ehr_agent_tools.config import KNOWLEDGE_BASE_PATH


class TextbookStructuredQuery:
    """Structured query helper for the medical textbook knowledge base."""

    def __init__(self):
        self.knowledge_base_path = Path(KNOWLEDGE_BASE_PATH)
        self.sections: List[Dict[str, Any]] = []
        self.section_lookup: Dict[tuple, Dict[str, Any]] = {}
        self.books: Dict[str, Dict[str, Any]] = {}
        self.is_initialized = False

    def _load_textbooks(self):
        """Load textbook metadata and pre-split sections."""
        if self.is_initialized:
            return

        if not self.knowledge_base_path.exists():
            print(f"Warning: Knowledge base not found at {self.knowledge_base_path}")
            return

        section_splitter = re.compile(r"\n\s*\n", re.MULTILINE)

        for file_path in sorted(self.knowledge_base_path.rglob("*.txt")):
            try:
                content = file_path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                content = file_path.read_text(encoding="utf-8", errors="ignore")

            relative_path = file_path.relative_to(self.knowledge_base_path)
            language = relative_path.parts[0] if len(relative_path.parts) > 1 else "unknown"
            title = file_path.stem

            raw_sections = [
                section.strip()
                for section in section_splitter.split(content)
                if section and section.strip()
            ]

            section_records = []
            for section_index, section_text in enumerate(raw_sections):
                if len(section_text) < 40:
                    continue
                record = {
                    "content": section_text,
                    "source_file": str(relative_path),
                    "language": language,
                    "title": title,
                    "section_index": section_index,
                }
                self.sections.append(record)
                self.section_lookup[(str(relative_path), section_index)] = record
                section_records.append(record)

            self.books[str(relative_path)] = {
                "language": language,
                "title": title,
                "num_sections": len(section_records),
                "preview": section_records[0]["content"][:200] if section_records else "",
            }

        self.is_initialized = True
        print(f"Indexed {len(self.sections)} sections from {len(self.books)} textbooks")

    def list_books(self, language: Optional[str] = None, limit: int = 20) -> List[Dict[str, Any]]:
        """List available textbooks with metadata."""
        self._load_textbooks()

        books = [
            {"source_file": source_file, **meta}
            for source_file, meta in self.books.items()
            if not language or meta["language"].lower() == language.lower()
        ]

        books.sort(key=lambda entry: (entry["language"], entry["title"]))
        return books[:limit]

    def search_sections(
        self,
        keyword: str,
        language: Optional[str] = None,
        book_keyword: Optional[str] = None,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """Search textbook sections by keyword with optional filters."""
        self._load_textbooks()
        if not keyword:
            return []

        keyword_lower = keyword.lower()
        matches: List[Dict[str, Any]] = []
        keyword_pattern = re.compile(re.escape(keyword), re.IGNORECASE)

        for section in self.sections:
            content_lower = section["content"].lower()
            if keyword_lower not in content_lower:
                continue

            if language and section["language"].lower() != language.lower():
                continue

            if book_keyword and book_keyword.lower() not in section["source_file"].lower():
                continue

            snippet = self._build_snippet(section["content"], keyword_pattern)
            matches.append(
                {
                    "source_file": section["source_file"],
                    "section_index": section["section_index"],
                    "language": section["language"],
                    "title": section["title"],
                    "snippet": snippet,
                }
            )

        matches.sort(key=lambda item: len(item["snippet"]))
        return matches[:limit]

    @staticmethod
    def _build_snippet(content: str, pattern: re.Pattern) -> str:
        """Build a contextual snippet around the first match."""
        match = pattern.search(content)
        if match:
            start = max(0, match.start() - 150)
            end = min(len(content), match.end() + 150)
            snippet = content[start:end].strip()
        else:
            snippet = content[:300].strip()
        return snippet.replace("\n", " ")

    def get_section(self, source_file: str, section_index: int) -> Optional[Dict[str, Any]]:
        """Retrieve a specific section by file and index."""
        self._load_textbooks()
        return self.section_lookup.get((source_file, section_index))


class StructuredQueryTool(Tool):
    """
    Structured query tool for navigating the medical textbook knowledge base.

    This tool provides structured access to the curated medical textbook knowledge base.
    It supports listing available textbooks, searching sections by keyword with filters,
    and retrieving full sections for detailed review.
    
    Features:
    - List available textbooks with language metadata
    - Search textbook sections by keyword with optional filters
    - Retrieve full sections for detailed review
    """

    name = "textbook_structured_query"
    description = (
        "Structured lookup tool for the curated medical textbook knowledge base. "
        "Supports listing books, keyword-filtered section retrieval, and fetching full sections "
        "for precise grounding in authoritative medical sources. "
        "Use this tool when you need structured access to specific textbooks or sections."
    )
    inputs = {
        "query_type": {
            "type": "string",
            "description": "Type of query: 'list_books', 'search_sections', or 'get_section'"
        },
        "keyword": {
            "type": "string",
            "description": "[Optional] Keyword for section search queries",
            "nullable": True,
        },
        "language": {
            "type": "string",
            "description": "[Optional] Language filter (e.g., 'en', 'zh_paragraph')",
            "nullable": True,
        },
        "book_keyword": {
            "type": "string",
            "description": "[Optional] Filter sections by substring in file name",
            "nullable": True,
        },
        "source_file": {
            "type": "string",
            "description": "[Optional] Relative path of the textbook file for get_section",
            "nullable": True,
        },
        "section_index": {
            "type": "integer",
            "description": "[Optional] Section index within the textbook for get_section",
            "nullable": True,
        },
        "limit": {
            "type": "integer",
            "description": "[Optional] Maximum number of results (default depends on query)",
            "nullable": True,
        },
    }
    output_type = "string"

    def __init__(self):
        """
        Initialize structured query tool
        """
        super().__init__()
        self.query_handler: Optional[TextbookStructuredQuery] = None

    def setup(self):
        """Initialize the query handler"""
        if self.query_handler is None:
            self.query_handler = TextbookStructuredQuery()
        self.is_initialized = True

    def forward(
        self,
        query_type: str,
        keyword: str = None,
        language: str = None,
        book_keyword: str = None,
        source_file: str = None,
        section_index: int = None,
        limit: int = None,
    ) -> str:
        """
        Perform a structured query over the knowledge base
        
        Supports three query types:
        - 'list_books': List available textbooks with metadata
        - 'search_sections': Search sections by keyword with optional filters
        - 'get_section': Retrieve a full section by source_file and section_index
        """
        if not self.query_handler:
            self.setup()

        query_type = (query_type or "").lower()

        if query_type == "list_books":
            limit = limit or 20
            books = self.query_handler.list_books(language=language, limit=limit)
            if not books:
                return "No textbooks found for the requested criteria."

            output_lines = [f"Found {len(books)} textbooks (showing up to {limit}):\n"]
            for idx, book in enumerate(books, 1):
                output_lines.append(
                    f"=== Book {idx} ===\n"
                    f"Source File: {book['source_file']}\n"
                    f"Language: {book['language']}\n"
                    f"Title: {book['title']}\n"
                    f"Sections: {book['num_sections']}\n"
                    f"Preview: {book['preview'][:200]}...\n"
                )
            return "\n".join(output_lines)

        if query_type == "search_sections":
            limit = limit or 10
            results = self.query_handler.search_sections(
                keyword=keyword or "",
                language=language,
                book_keyword=book_keyword,
                limit=limit,
            )
            if not results:
                return f"No sections found for keyword '{keyword}'."

            output_lines = [
                f"Found {len(results)} sections matching '{keyword}' (showing up to {limit}):\n"
            ]
            for idx, result in enumerate(results, 1):
                output_lines.append(
                    f"=== Section {idx} ===\n"
                    f"Source File: {result['source_file']}\n"
                    f"Language: {result['language']}\n"
                    f"Title: {result['title']}\n"
                    f"Section Index: {result['section_index']}\n"
                    f"Snippet: {result['snippet']}...\n"
                )
            return "\n".join(output_lines)

        if query_type == "get_section":
            if not source_file:
                return "source_file is required for 'get_section' queries."

            section_index = section_index or 0
            section = self.query_handler.get_section(source_file, section_index)
            if not section:
                return f"Section not found for {source_file} at index {section_index}."

            output_lines = [
                f"Source File: {section['source_file']}",
                f"Language: {section['language']}",
                f"Title: {section['title']}",
                f"Section Index: {section['section_index']}",
                "\n=== Section Content ===\n",
                section["content"],
            ]
            return "\n".join(output_lines)

        return (
            f"Unknown query type: {query_type}. "
            "Use 'list_books', 'search_sections', or 'get_section'."
        )

